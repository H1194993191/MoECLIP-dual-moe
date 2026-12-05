import os
import argparse
import numpy as np
from tqdm import tqdm
import logging
from glob import glob
from datetime import datetime
import secrets
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import ipdb
from utils import setup_seed
from model.moe_adapter import MoECLIP
from model.clip import create_model
from dataset import get_dataset
from forward_utils import (
    get_adapted_single_class_text_embedding,
    get_anomaly_text_context,
    calculate_similarity_map,
    calculate_seg_loss,
)
import warnings

warnings.filterwarnings("ignore")

cpu_num = 4

os.environ["OMP_NUM_THREADS"] = str(cpu_num)
os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
os.environ["MKL_NUM_THREADS"] = str(cpu_num)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
torch.set_num_threads(cpu_num)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    save_path: str,
    scheduler=None,
):
    checkpoint = {
        "epoch": epoch + 1,
        "optimizer_state_dict": optimizer.state_dict(),
        "text_adapter": model.text_adapter.state_dict(),
        "image_adapter": model.image_adapter.state_dict(),
    }
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    
    ckp_path = os.path.join(save_path, f"moe_epoch_{epoch + 1}.pth")
    torch.save(checkpoint, ckp_path)
    last_ckp_path = os.path.join(save_path, "moe_last.pth")
    torch.save(checkpoint, last_ckp_path)
    
    print(f"Successfully saved checkpoint for epoch {epoch + 1} to {last_ckp_path}")


def load_v1_warmstart(model: nn.Module, checkpoint_path: str, device, logger: logging.Logger):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    source_text = checkpoint["text_adapter"]
    if any(key.startswith("moe_adapters.") for key in source_text):
        source_prefix = "moe_adapters"
    elif any(key.startswith("moe_adapters_normal.") for key in source_text):
        source_prefix = "moe_adapters_normal"
    else:
        raise KeyError("No shared text MoE pool found in the v1 checkpoint")

    mapped_text = {}
    optional_adapter_keys = ("visual_router_proj.", "residual_gates.")
    for target_key, target_value in model.text_adapter.state_dict().items():
        if target_key.startswith(optional_adapter_keys):
            continue
        if target_key.startswith("moe_adapters_normal."):
            source_key = target_key.replace("moe_adapters_normal.", source_prefix + ".", 1)
        elif target_key.startswith("moe_adapters_abnormal."):
            source_key = target_key.replace("moe_adapters_abnormal.", source_prefix + ".", 1)
        else:
            source_key = target_key
        if source_key not in source_text:
            raise KeyError(f"Missing v1 weight required by v4: {source_key}")
        if source_text[source_key].shape != target_value.shape:
            raise ValueError(
                f"Shape mismatch for {source_key}: {source_text[source_key].shape} "
                f"vs {target_value.shape}"
            )
        mapped_text[target_key] = source_text[source_key]

    incompatible = model.text_adapter.load_state_dict(mapped_text, strict=False)
    allowed_missing = {
        key for key in incompatible.missing_keys if key.startswith(optional_adapter_keys)
    }
    if set(incompatible.missing_keys) != allowed_missing or incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected v4 warm-start loading result: {incompatible}")
    model.image_adapter.load_state_dict(checkpoint["image_adapter"], strict=True)
    logger.info(
        "Loaded v1 warm start from %s; copied %s to both text state pools",
        checkpoint_path,
        source_prefix,
    )


def train_adapter(
    adapted_model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler,
    device: str,
    start_epoch: int,
    save_path: str,
    end_epoch: int,
    dataset_name: str,
    img_size: int,
    logger: logging.Logger,
    balance_loss_lambda: float,
    etf_loss_lambda: float,
    text_balance_loss_lambda: float,
    text_etf_loss_lambda: float,
    use_visual_router: bool = True,
    use_text_guided_visual_router: bool = False,
    detach_text_router_context: bool = False,
    train_abnormal_only: bool = False,
    text_anchor_loss_lambda: float = 0.0,
    grad_clip_norm: float = 0.0,
):

    for epoch in range(start_epoch, end_epoch):
        adapted_model.train()
        adapted_model.clipmodel.eval()
        if train_abnormal_only:
            adapted_model.image_adapter.eval()
            adapted_model.text_adapter["proj"].eval()
            adapted_model.text_adapter["moe_adapters_normal"].eval()
            adapted_model.text_adapter["visual_router_proj"].eval()
            adapted_model.text_adapter["moe_adapters_abnormal"].train()

        logger.info(f"training epoch {epoch+1}:")

        loss_list = []
        anchor_loss_list = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{end_epoch}")
        for step, input_data in enumerate(pbar):
            image = input_data["image"].to(device)
            mask = input_data["mask"].to(device)
            label = input_data["label"].to(device)
            class_names = input_data["class_name"]

            reference_text_feature_dict = {}
            if text_anchor_loss_lambda > 0:
                normal_pool = adapted_model.text_adapter["moe_adapters_normal"]
                normal_pool_was_training = normal_pool.training
                use_state_pools = adapted_model.use_state_pools
                normal_pool.eval()
                adapted_model.use_state_pools = False
                try:
                    with torch.no_grad():
                        for class_name in sorted(set(class_names)):
                            reference_text_feature_dict[class_name] = \
                                get_adapted_single_class_text_embedding(
                                    adapted_model, dataset_name, class_name, device
                                )
                finally:
                    adapted_model.use_state_pools = use_state_pools
                    normal_pool.train(normal_pool_was_training)

            if use_visual_router:
                # V2 需要先得到逐样本视觉上下文；与 V6 互斥。
                patch_features, det_feature, aux_loss, special_loss = adapted_model(image)

            text_balance_losses = []
            text_etf_losses = []
            if use_visual_router:
                # 第二次修改：视觉引导文本路由。逐样本用自身视觉上下文路由文本专家，
                # 文本特征随图像变化（不再按类共享）。detach 使视觉上下文仅作条件、
                # 不回传梯度到视觉分支，保证训练稳定。
                text_feature_list = []
                for b in range(len(class_names)):
                    text_embedding, text_balance_loss, text_etf_loss = \
                        get_adapted_single_class_text_embedding(
                            adapted_model, dataset_name, class_names[b], device,
                            return_aux=True, visual_context=det_feature[b].detach()
                        )
                    text_feature_list.append(text_embedding)
                    text_balance_losses.append(text_balance_loss)
                    text_etf_losses.append(text_etf_loss)
            else:
                # V1/V6 的文本均按类别编码，对同类所有图像保持稳定。
                epoch_text_feature_dict = {}
                for class_name in list(set(class_names)):
                    text_embedding, text_balance_loss, text_etf_loss = \
                        get_adapted_single_class_text_embedding(
                            adapted_model, dataset_name, class_name, device, return_aux=True
                        )
                    epoch_text_feature_dict[class_name] = text_embedding
                    text_balance_losses.append(text_balance_loss)
                    text_etf_losses.append(text_etf_loss)
                text_feature_list = [
                    epoch_text_feature_dict[class_name] for class_name in class_names
                ]
            epoch_text_feature = torch.stack(text_feature_list, dim=0)
            text_balance_loss = torch.stack(text_balance_losses).mean()
            text_etf_loss = torch.stack(text_etf_losses).mean()

            if use_text_guided_visual_router:
                # V6：以正常/异常文本差异条件化视觉 patch 路由，文本本身不随图像变化。
                text_context = get_anomaly_text_context(epoch_text_feature)
                if detach_text_router_context:
                    text_context = text_context.detach()
                patch_features, det_feature, aux_loss, special_loss = adapted_model(
                    image, text_context=text_context
                )
            elif not use_visual_router:
                patch_features, det_feature, aux_loss, special_loss = adapted_model(image)

            if text_anchor_loss_lambda > 0:
                reference_text_feature = torch.stack(
                    [reference_text_feature_dict[name] for name in class_names], dim=0
                )
                text_anchor_loss = (
                    1 - F.cosine_similarity(
                        epoch_text_feature[:, :, 1],
                        reference_text_feature[:, :, 1],
                        dim=-1,
                    )
                ).mean()
            else:
                text_anchor_loss = epoch_text_feature.new_zeros(())

            loss = 0.0
            det_feature = det_feature.unsqueeze(1)  # (B,1,D)
            cls_preds = torch.matmul(det_feature, epoch_text_feature)[:, 0]
            loss += F.cross_entropy(cls_preds, label)

            for f in patch_features:
                # f: (B, patch_num, D)
                patch_preds = calculate_similarity_map(f, epoch_text_feature, img_size)  # (B,C,H,W)
                # segmentation loss
                loss += calculate_seg_loss(patch_preds, mask)

            loss += aux_loss * balance_loss_lambda
            loss += special_loss * etf_loss_lambda
            loss += text_balance_loss * text_balance_loss_lambda
            loss += text_etf_loss * text_etf_loss_lambda
            loss += text_anchor_loss * text_anchor_loss_lambda
            # backward
            optimizer.zero_grad()
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None],
                    grad_clip_norm,
                )
            optimizer.step()
            
            if scheduler:
                scheduler.step()
            
            loss_item = loss.item()
            loss_list.append(loss_item)
            anchor_loss_list.append(text_anchor_loss.item())
            pbar.set_postfix({"loss": loss_item, "anchor": text_anchor_loss.item()})

        avg_epoch_loss = np.mean(loss_list)
        logger.info(f"Average loss for epoch {epoch+1}: {avg_epoch_loss}")
        if text_anchor_loss_lambda > 0:
            logger.info(
                f"Average abnormal text anchor loss for epoch {epoch+1}: {np.mean(anchor_loss_list)}"
            )
        if adapted_model.use_text_layer_gates:
            layer_weights = [
                2 * adapted_model.t_w * torch.sigmoid(
                    adapted_model.text_adapter["residual_gates"][f"layer_{idx}"]
                ).item()
                for idx in range(len(adapted_model.text_moe_layers))
            ]
            logger.info(
                "Text MoE residual weights after epoch %d: %s",
                epoch + 1,
                [round(weight, 6) for weight in layer_weights],
            )
        if adapted_model.use_text_guided_visual_router:
            projection_norms = [
                proj.weight.norm().item()
                for proj in adapted_model.image_adapter["text_router_projs"]
            ]
            logger.info(
                "Text-to-visual router projection norms after epoch %d: %s",
                epoch + 1,
                [round(norm, 6) for norm in projection_norms],
            )
        
        save_checkpoint(
            model=adapted_model,
            optimizer=optimizer,
            epoch=epoch,
            save_path=save_path,
            scheduler=scheduler,
        )
        
    return adapted_model


def main():
    
    parser = argparse.ArgumentParser(description="Training")
    # model
    parser.add_argument(
        "--model_name",
        type=str,
        default="ViT-L-14-336",
        help="clip model to use (default: ViT-L-14-336)",
    )
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--relu", action="store_true", help="use relu after projection")
    # MoE hyperparameters
    parser.add_argument("--moe_r", type=int, default=8, help="LoRA rank r for vision MoE experts")
    parser.add_argument("--moe_lora_alpha", type=int, default=16, help="LoRA alpha for vision MoE experts")
    parser.add_argument("--moe_num_experts", type=int, default=4, help="Number of vision MoE experts")
    parser.add_argument("--moe_top_k", type=int, default=2, help="Top-k vision experts to route to")
    parser.add_argument("--text_moe_r", type=int, default=8, help="LoRA rank r for text MoE experts")
    parser.add_argument("--text_moe_lora_alpha", type=int, default=16, help="LoRA alpha for text MoE experts")
    parser.add_argument("--text_moe_num_experts", type=int, default=4, help="Number of text MoE experts")
    parser.add_argument("--text_moe_top_k", type=int, default=2, help="Top-k text experts to route to")
    parser.add_argument("--no_use_fofs", action="store_false", help="Use fixed-A LoRA partitioning (default: True)")
    parser.add_argument("--balance_loss_lambda", type=float, default=0.01, help="Weight for vision load balancing loss")
    parser.add_argument("--etf_loss_lambda", type=float, default=0.01, help="Weight for vision ETF loss")
    parser.add_argument("--text_balance_loss_lambda", type=float, default=0.01, help="Weight for text load balancing loss")
    parser.add_argument("--text_etf_loss_lambda", type=float, default=0.01, help="Weight for text ETF loss")
    parser.add_argument(
        "--use_visual_router",
        action="store_true",
        dest="use_visual_router",
        help="Enable visually-guided text routing (v2, found to hurt ZSAD); default off",
    )
    parser.add_argument(
        "--use_text_guided_visual_router",
        action="store_true",
        help="v6: use class-level normal/abnormal text directions to condition visual MoE routing",
    )
    parser.add_argument(
        "--detach_text_router_context",
        action="store_true",
        help="v6-B: stop gradients from visual routing through the text condition",
    )
    parser.add_argument(
        "--no_state_pools",
        action="store_false",
        dest="use_state_pools",
        help="Disable state-aware dual expert pools (v3); fall back to shared single text pool (v1)",
    )
    parser.add_argument(
        "--use_text_layer_gates",
        action="store_true",
        help="v5: learn a bounded residual weight independently for each text MoE layer",
    )
    parser.add_argument(
        "--moe_layers",
        type=str,
        default="5,11,17,23",
        help="Comma-separated vision layer indices where MoE is applied",
    )
    parser.add_argument(
        "--text_moe_layers",
        type=str,
        default="8,11",
        help="Comma-separated text layer indices where MoE is applied; empty disables text MoE",
    )
    # training
    parser.add_argument("--dataset", type=str, default="VisA")
    parser.add_argument(
        "--training_mode",
        type=str,
        default="full_shot",
        choices=["few_shot", "full_shot"],
    )
    parser.add_argument("--shot", type=int, default=32, help="number of shots (0 means full shot)")
    parser.add_argument("--image_batch_size", type=int, default=2)
    parser.add_argument("--epoch", type=int, default=20, help="epochs for stage2")
    parser.add_argument("--lr", type=float, default=0.00005, help="learning rate")
    parser.add_argument(
        "--init_from_v1",
        type=str,
        default="",
        help="v4: initialize both text state pools and all other adapters from this v1 checkpoint",
    )
    parser.add_argument(
        "--train_abnormal_only",
        action="store_true",
        help="v4: freeze vision, text projection and normal pool; train only the abnormal text pool",
    )
    parser.add_argument(
        "--text_anchor_loss_lambda",
        type=float,
        default=0.0,
        help="v4: weight of the cosine anchor between current and v1 abnormal text embeddings",
    )
    parser.add_argument(
        "--grad_clip_norm",
        type=float,
        default=0.0,
        help="Gradient clipping norm; 0 disables clipping",
    )
    # exp
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--save_path", type=str, default="ckpt/baseline")
    # hyper-parameters
    parser.add_argument("--image_adapt_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_weight", type=float, default=0.1)
    parser.add_argument("--image_adapt_until", type=int, default=6)
    # spatial aggregation controls
    parser.add_argument(
        "--no_use_paa",
        action="store_false",
        help="Whether to use patch average aggregation (true/false)",
    )
    parser.add_argument(
        "--seg_proj_sharing_strategy",
        type=str,
        choices=["separate", "shared"],
        default="shared",
        help="Projector sharing strategy when using spatial aggregation",
    )
    args = parser.parse_args()
    if args.use_visual_router and args.use_text_guided_visual_router:
        parser.error("V2 visual-guided text routing and V6 text-guided visual routing are mutually exclusive")
    if args.detach_text_router_context and not args.use_text_guided_visual_router:
        parser.error("--detach_text_router_context requires --use_text_guided_visual_router")
    if args.use_text_guided_visual_router and args.use_state_pools:
        parser.error("V6 follows the V1 shared text pool; use --no_state_pools")
    if args.use_text_guided_visual_router and args.init_from_v1:
        parser.error("V6 currently trains from scratch; do not combine it with --init_from_v1")
    if args.train_abnormal_only and not args.init_from_v1:
        parser.error("--train_abnormal_only requires --init_from_v1")
    if args.text_anchor_loss_lambda < 0 or args.grad_clip_norm < 0:
        parser.error("Loss weights and gradient clipping norm must be non-negative")
    if args.text_anchor_loss_lambda > 0 and not args.init_from_v1:
        parser.error("--text_anchor_loss_lambda requires --init_from_v1")
    if args.train_abnormal_only and args.use_visual_router:
        parser.error("v4 abnormal-only training does not support --use_visual_router")
    if args.train_abnormal_only and not args.use_state_pools:
        parser.error("v4 abnormal-only training requires state pools; do not use --no_state_pools")
    # ========================================================

    setup_seed(args.seed)

    os.makedirs(args.save_path, exist_ok=True)
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    logger.propagate = False
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    log_file = os.path.join(args.save_path, "train.log")
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
    logger.info("args: %s", vars(args))

    # set device
    use_cuda = torch.cuda.is_available()

    device = torch.device("cuda:0" if use_cuda else "cpu")

    clip_model = create_model(
        model_name=args.model_name,
        img_size=args.img_size,
        device=device,
        pretrained="openai",
        require_pretrained=True,
    )
    clip_model.eval()
    try:
        moe_layers = [int(x.strip()) for x in args.moe_layers.split(',') if x.strip() != ""]
    except Exception:
        moe_layers = [5, 11, 17, 23]
    try:
        text_moe_layers = [int(x.strip()) for x in args.text_moe_layers.split(',') if x.strip() != ""]
    except Exception:
        text_moe_layers = [8, 11]

    model = MoECLIP(
        clip_model=clip_model,
        use_paa=args.no_use_paa,
        seg_proj_sharing_strategy=args.seg_proj_sharing_strategy,
        image_adapt_weight=args.image_adapt_weight,
        text_adapt_weight=args.text_adapt_weight,
        moe_r=args.moe_r,
        use_fofs=args.no_use_fofs,
        moe_lora_alpha=args.moe_lora_alpha,
        moe_num_experts=args.moe_num_experts,
        moe_top_k=args.moe_top_k,
        text_moe_r=args.text_moe_r,
        text_moe_lora_alpha=args.text_moe_lora_alpha,
        text_moe_num_experts=args.text_moe_num_experts,
        text_moe_top_k=args.text_moe_top_k,
        moe_layers=moe_layers,
        text_moe_layers=text_moe_layers,
        use_state_pools=args.use_state_pools,
        use_text_layer_gates=args.use_text_layer_gates,
        use_text_guided_visual_router=args.use_text_guided_visual_router,
        relu=args.relu,
    ).to(device)
    model.eval()
    if args.init_from_v1:
        load_v1_warmstart(model, args.init_from_v1, device, logger)
    
    for param in model.parameters():
        param.requires_grad = False
    params_to_train = []
    
    for name, param in model.text_adapter.named_parameters():
        is_trainable_pool = (
            name.startswith("moe_adapters_abnormal.") if args.train_abnormal_only else True
        )
        param.requires_grad = is_trainable_pool and not (
            args.no_use_fofs and "lora_A" in name
        )
    params_to_train.append(
        {"params": [param for param in model.text_adapter.parameters() if param.requires_grad]}
    )

    image_params = []
    if args.train_abnormal_only:
        for param in model.image_adapter.parameters():
            param.requires_grad = False
        logger.info("v4: only abnormal text MoE parameters are trainable")
    elif args.no_use_fofs:
        for name, param in model.image_adapter.named_parameters():
            if "lora_A" in name:
                param.requires_grad = False 
            else:
                param.requires_grad = True
                image_params.append(param)

        params_to_train.append({"params": image_params})

        for name, param in model.named_parameters():
            if "lora_A" in name:
                print(f"{name}: requires_grad={param.requires_grad}")
    else:
        for param in model.image_adapter.parameters():
            param.requires_grad = True
        params_to_train.append({"params": model.image_adapter.parameters()})
    
    optimizer = torch.optim.Adam(
        params_to_train,
        lr=args.lr,
        betas=(0.5, 0.999),
    )

    image_scheduler = MultiStepLR(optimizer, milestones=[16000, 32000], gamma=0.5)
    # ========================================================
    # load checkpoints if exists        
    start_epoch = 0
    last_ckp_path = os.path.join(args.save_path, "moe_last.pth")
    if os.path.exists(last_ckp_path):
        logger.info(f"Resuming from checkpoint: {last_ckp_path}")
        checkpoint = torch.load(last_ckp_path, map_location=device)
        
        model.load_text_adapter_checkpoint(checkpoint["text_adapter"])
        model.image_adapter.load_state_dict(checkpoint["image_adapter"], strict=True)
        
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            image_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            logger.info("Restored learning-rate scheduler state.")
        else:
            logger.warning(
                "Checkpoint has no scheduler state; using a fresh scheduler for backward compatibility."
            )
        start_epoch = checkpoint["epoch"]

        logger.info(f"Resumed from epoch {start_epoch}.")
    else:
        logger.info("No checkpoint found, starting from scratch.")
        
    # ========================================================
    # load dataset
    if args.training_mode == "full_shot":
        args.shot = -1
    kwargs = {"num_workers": 4, "pin_memory": True} if use_cuda else {}
    logger.info("loading dataset ...")
    text_dataset, image_dataset = get_dataset(
        args.dataset,
        args.img_size,
        args.training_mode,
        args.shot,
        "train",
        logger,
    )
    
    logger.info("loading image adaptation dataset ...")
    all_dataloader = torch.utils.data.DataLoader(
        image_dataset, batch_size=args.image_batch_size, shuffle=True, **kwargs
    )
    # ========================================================
    # training
    #torch.cuda.empty_cache()

    model = train_adapter(
        adapted_model=model,
        train_loader=all_dataloader,
        optimizer=optimizer,
        scheduler=image_scheduler,
        device=device,
        start_epoch=start_epoch,
        dataset_name=args.dataset,
        end_epoch=args.epoch,
        save_path=args.save_path,
        img_size=args.img_size,
        logger=logger,
        balance_loss_lambda=args.balance_loss_lambda,
        etf_loss_lambda=args.etf_loss_lambda,
        text_balance_loss_lambda=args.text_balance_loss_lambda,
        text_etf_loss_lambda=args.text_etf_loss_lambda,
        use_visual_router=args.use_visual_router,
        use_text_guided_visual_router=args.use_text_guided_visual_router,
        detach_text_router_context=args.detach_text_router_context,
        train_abnormal_only=args.train_abnormal_only,
        text_anchor_loss_lambda=args.text_anchor_loss_lambda,
        grad_clip_norm=args.grad_clip_norm,
    )


if __name__ == "__main__":
    main()
