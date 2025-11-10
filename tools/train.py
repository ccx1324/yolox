# -*- coding: utf-8 -*-
# 训练入口脚本
# 用法:
#   python tools/train.py --config configs/yolox_s_complete_exp.py

import argparse
import importlib.util
import sys
from pathlib import Path
import torch


def load_config_module(config_path: str):
	config_path = Path(config_path).resolve()
	if not config_path.exists():
		raise FileNotFoundError(f"找不到配置文件: {config_path}")
	spec = importlib.util.spec_from_file_location("exp_config", str(config_path))
	module = importlib.util.module_from_spec(spec)
	assert spec and spec.loader
	spec.loader.exec_module(module)
	return module


def main():
	# 将项目根目录加入 sys.path
	ROOT = Path(__file__).resolve().parents[1]
	if str(ROOT) not in sys.path:
		sys.path.append(str(ROOT))

	parser = argparse.ArgumentParser(description="YOLOX Training Entry")
	parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "yolox_s_complete_exp.py"), help="实验配置文件路径 (.py)")
	parser.add_argument("--viz-after", type=int, default=0, help="训练结束后可视化样本数量(>0启用)")
	parser.add_argument("--viz-save-dir", type=str, default=str(ROOT / "outputs" / "viz"), help="可视化结果保存目录")
	parser.add_argument("--viz-score-thr", type=float, default=0.1, help="可视化与导出时的预测分数阈值 (obj*cls)")
	# 断点续训与按 epoch 保存
	parser.add_argument("--resume", type=str, default="", help="从检查点恢复训练的文件路径(.pt)")
	parser.add_argument("--resume-weights-only", action="store_true", help="仅加载模型权重，不恢复优化器/调度器/训练状态（用于阶段切换）")
	parser.add_argument("--save-every-epoch", type=int, default=0, help="每多少个 epoch 保存一次(>0启用；例如1表示每个epoch都保存)")
	parser.add_argument("--save-dir", type=str, default=str(ROOT / "outputs" / "checkpoints"), help="检查点保存目录")
	parser.add_argument("--eval-every", type=int, default=0, help="每多少个 epoch 评估一次 COCO mAP(>0启用，需配置 val_loader)")
	args = parser.parse_args()

	print(f"🔧 加载配置: {args.config}")
	cfg_mod = load_config_module(args.config)

	# 性能加速：针对固定分辨率/卷积网络，开启 cuDNN benchmark；在支持的 GPU 上开启 TF32
	try:
		if torch.backends.cudnn is not None:
			torch.backends.cudnn.benchmark = True
	except Exception:
		pass
	try:
		if hasattr(torch, 'set_float32_matmul_precision'):
			torch.set_float32_matmul_precision('high')
	except Exception:
		pass

	# 配置可以以变量集合或单个 config 字典提供
	if hasattr(cfg_mod, "config"):
		config = cfg_mod.config
	else:
		# 组装常见键
		keys = [
			"trainer",
			"model",
			"train_loader",
			"val_loader",
			"optimizer",
			"scheduler",
			"loss_fn",
			"loss_weight_scheduler",
			"callbacks",
		]
		config = {k: getattr(cfg_mod, k) for k in keys if hasattr(cfg_mod, k)}

	from src.trainer.builder import TrainerBuilder

	print("🛠️  构建 Trainer ...")
	builder = TrainerBuilder(config)
	trainer = builder.build()

	# 如果指定了 --resume，则在开训前恢复
	if args.resume:
		try:
			if args.resume_weights_only:
				# 仅加载模型权重，用于“阶段切换”场景，避免继承上一阶段的 epoch/优化器/调度器状态
				from src.trainer.checkpoint import CheckpointHandler
				print(f"🔄 仅加载模型权重: {args.resume}")
				ckpt = CheckpointHandler.load(args.resume)
				state_dict = CheckpointHandler.extract_model_state_dict(ckpt)
				if state_dict is None:
					# 兼容：若 ckpt 是完整字典
					if isinstance(ckpt, dict):
						state_dict = ckpt.get('model_state_dict', None)
				if state_dict is None:
					raise RuntimeError("检查点中未找到模型权重(model_state_dict)")
				missing, unexpected = builder.model.load_state_dict(state_dict, strict=False)
				if missing:
					print(f"[weights-only] missing keys: {len(missing)} (前5个): {missing[:5]}")
				if unexpected:
					print(f"[weights-only] unexpected keys: {len(unexpected)} (前5个): {unexpected[:5]}")
				# 明确将训练状态从 0 开始
				trainer.state.epoch = 0
				trainer.state.global_step = 0
				print("模型权重已加载，训练状态已从 0 开始（不恢复优化器/调度器）。")
			else:
				print(f"从检查点恢复: {args.resume}")
				trainer.load_checkpoint(args.resume)
		except Exception as re:
			print(f"恢复失败，将从头开始: {re}")

	# 如果指定了每epoch保存，则动态添加一个保存回调
	if args.save_every_epoch and args.save_every_epoch > 0:
		from src.trainer.base import Callback
		from src.trainer.checkpoint import CheckpointHandler

		class EpochCheckpointSaver(Callback):
			def __init__(self, save_dir: Path, exp_name: str, interval: int = 1, priority: int = 55):
				super().__init__(priority=priority)
				self.save_dir = Path(save_dir)
				self.exp_name = exp_name
				self.interval = max(1, int(interval))
				self.save_dir.mkdir(parents=True, exist_ok=True)

			def on_epoch_end(self, state, **kwargs):
				training_loop = kwargs.get('training_loop')
				if training_loop is None:
					return
				if (state.epoch % self.interval) != 0:
					return
				ckpt = {
					'model_state_dict': training_loop.model.state_dict(),
					'optimizer_state_dict': getattr(training_loop, 'optimizer', None).state_dict() if getattr(training_loop, 'optimizer', None) is not None else None,
					'lr_scheduler_state_dict': getattr(training_loop, 'lr_scheduler', None).state_dict() if getattr(training_loop, 'lr_scheduler', None) is not None else None,
					'trainer_state': state.to_dict() if hasattr(state, 'to_dict') else None,
				}
				fname = f"{self.exp_name}_epoch{state.epoch:04d}.pt"
				path = self.save_dir / fname
				CheckpointHandler.save(ckpt, str(path))
				try:
					print(f"💾 已保存: {path}")
				except Exception:
					pass

			def on_train_end(self, state, **kwargs):
				training_loop = kwargs.get('training_loop')
				if training_loop is None:
					return
				ckpt = {
					'model_state_dict': training_loop.model.state_dict(),
					'optimizer_state_dict': getattr(training_loop, 'optimizer', None).state_dict() if getattr(training_loop, 'optimizer', None) is not None else None,
					'lr_scheduler_state_dict': getattr(training_loop, 'lr_scheduler', None).state_dict() if getattr(training_loop, 'lr_scheduler', None) is not None else None,
					'trainer_state': state.to_dict() if hasattr(state, 'to_dict') else None,
				}
				path = self.save_dir / f"{self.exp_name}_last.pt"
				CheckpointHandler.save(ckpt, str(path))
				try:
					print(f"💾 训练结束保存: {path}")
				except Exception:
					pass

		saver = EpochCheckpointSaver(save_dir=Path(args.save_dir), exp_name=getattr(cfg_mod, 'exp_name', 'experiment'), interval=args.save_every_epoch)
		# 将回调挂到现有的回调处理器
		try:
			trainer.callback_handler.add_callback(saver)
		except Exception as ce:
			print(f"添加保存回调失败（不影响训练）: {ce}")

	# 如果指定了评估间隔且存在 val_loader，则添加周期性 COCO mAP 评估回调
	if args.eval_every and args.eval_every > 0 and getattr(builder, 'val_loader', None) is not None:
		from src.trainer.base import Callback
		from src.inference.postprocess import decode_and_nms
		
		class PeriodicCOCOEval(Callback):
			def __init__(self, val_loader, interval: int = 50, score_thr: float = 0.001, nms_thresh: float = 0.65, class_agnostic: bool = False, priority: int = 60):
				super().__init__(priority=priority)
				self.val_loader = val_loader
				self.interval = max(1, int(interval))
				self.score_thr = float(score_thr)
				self.nms_thresh = float(nms_thresh)
				self.class_agnostic = bool(class_agnostic)
			
			def on_epoch_end(self, state, **kwargs):
				# 间隔控制：在 1-based epoch 间隔触发（更符合“每50个epoch评一次”的直觉）
				if ((state.epoch + 1) % self.interval) != 0:
					return
				training_loop = kwargs.get('training_loop')
				if training_loop is None:
					return
				model = training_loop.model
				device = training_loop.device
				model.eval()
				# 取出底层 COCO 数据集，获取 cat_ids 与 ann_path
				ds = self.val_loader.dataset
				underlying = getattr(ds, 'dataset', ds)
				ann_path = getattr(underlying, 'ann_path', None)
				cat_ids = getattr(underlying, 'cat_ids', None)
				idx_to_img_id = getattr(underlying, 'idx_to_img_id', None)
				img_info = getattr(underlying, 'img_info', None)
				if ann_path is None or cat_ids is None or idx_to_img_id is None or img_info is None:
					print("COCO评估跳过：val 数据集缺少必要元信息。")
					return
				# 构造预测条目
				results = []
				import torch
				with torch.no_grad():
					for i in range(len(ds)):
						# 为确保拿到 image_id，逐条从 dataset 读取
						if hasattr(ds, 'indices'):
							src_idx = ds.indices[i]
						else:
							src_idx = i
						img_id = idx_to_img_id[src_idx]
						W = img_info[img_id]['width']
						H = img_info[img_id]['height']
						img, _ = ds[i]
						preds = decode_and_nms(
							model(img.unsqueeze(0).to(device)),
							score_thresh=self.score_thr,
							nms_thresh=self.nms_thresh,
							class_agnostic=self.class_agnostic,
						)
						pred = preds[0].detach().cpu() if preds and preds[0].numel() > 0 else None
						if pred is None:
							continue
						# pred: [N,6] -> [x1,y1,x2,y2,score,cls]
						for row in pred:
							x1, y1, x2, y2, score, cls_idx = row.tolist()
							# 坐标夹紧并转 COCO xywh
							x1 = max(0.0, min(x1, W))
							y1 = max(0.0, min(y1, H))
							x2 = max(0.0, min(x2, W))
							y2 = max(0.0, min(y2, H))
							w = max(0.0, x2 - x1)
							h = max(0.0, y2 - y1)
							cat_id = int(cat_ids[int(cls_idx)])
							results.append({
								'image_id': int(img_id),
								'category_id': cat_id,
								'bbox': [float(x1), float(y1), float(w), float(h)],
								'score': float(score)
							})
				# 计算 COCO mAP
				try:
					from pycocotools.coco import COCO
					from pycocotools.cocoeval import COCOeval
					coco_gt = COCO(ann_path)
					if len(results) == 0:
						print("COCO评估：无预测，跳过。")
						return
					coco_dt = coco_gt.loadRes(results)
					eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
					eval.evaluate(); eval.accumulate(); eval.summarize()
					mAP = float(eval.stats[0])
					mAP50 = float(eval.stats[1])
					print(f"📊 COCO mAP@50:95={mAP:.4f}, mAP@50={mAP50:.4f} (epoch {state.epoch})")
				except Exception as ee:
					print(f"COCO评估失败（可能缺少 pycocotools）: {ee}")

		eval_cb = PeriodicCOCOEval(builder.val_loader, interval=args.eval_every)
		try:
			trainer.callback_handler.add_callback(eval_cb)
		except Exception as ecb:
			print(f"添加评估回调失败（不影响训练）: {ecb}")

	print("🚀 开始训练 ...")
	trainer.train()

	# 若未启用每epoch保存，则仍在训练结束后保存一份最终权重
	if not (args.save_every_epoch and args.save_every_epoch > 0):
		try:
			from src.trainer.checkpoint import CheckpointHandler
			exp_name = getattr(cfg_mod, 'exp_name', 'experiment')
			save_dir = Path(args.save_dir)
			save_dir.mkdir(parents=True, exist_ok=True)
			ckpt_path = save_dir / f"{exp_name}_last.pt"
			state = trainer.get_state()
			ckpt = {
				'model_state_dict': builder.model.state_dict(),
				'optimizer_state_dict': builder.optimizer.state_dict() if getattr(builder, 'optimizer', None) is not None else None,
				'lr_scheduler_state_dict': builder.lr_scheduler.state_dict() if getattr(builder, 'lr_scheduler', None) is not None else None,
				'trainer_state': state.to_dict() if hasattr(state, 'to_dict') else None,
			}
			CheckpointHandler.save(ckpt, str(ckpt_path))
			print(f"💾 训练结束已保存权重: {ckpt_path}")
		except Exception as save_e:
			print(f"保存最终检查点失败: {save_e}")

	# 训练结束后的可视化
	if args.viz_after and args.viz_after > 0:
		try:
			from src.utils.show import Visualizer
			from src.inference.postprocess import decode_and_nms
			import torch
			import os

			# 尝试获取数据集与类别名称
			ds = builder.train_loader.dataset
			# 兼容 Subset
			underlying = getattr(ds, 'dataset', ds)
			class_names = getattr(underlying, 'class_names', [f"class_{i}" for i in range(getattr(underlying, 'num_classes', 80))])
			# 自动探测 NormalizeTransform 的 mean/std 用于反归一化
			denorm_mean, denorm_std = None, None
			try:
				transforms = getattr(underlying, 'transforms', None)
				ops = getattr(transforms, 'transforms', None)
				if ops is not None:
					for op in ops:
						if op.__class__.__name__ == 'NormalizeTransform':
							denorm_mean = getattr(op, 'mean', None)
							denorm_std = getattr(op, 'std', None)
							break
			except Exception:
				pass

			viz = Visualizer(class_names=class_names, denorm_mean=denorm_mean, denorm_std=denorm_std)

			save_dir = Path(args.viz_save_dir)
			save_dir.mkdir(parents=True, exist_ok=True)

			# 推理所需
			model = builder.model
			device = builder.device if hasattr(builder, 'device') else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
			model.eval()
			viz_thr = float(args.viz_score_thr)

			def _to_xyxy(boxes_cxcywh):
				# boxes in pixel units
				cx, cy, w, h = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
				x1 = cx - w / 2.0
				y1 = cy - h / 2.0
				x2 = cx + w / 2.0
				y2 = cy + h / 2.0
				return torch.stack([x1, y1, x2, y2], dim=1)

			# 逐样本从数据集直接取，避免 collate 丢失置信度
			count = min(args.viz_after, len(ds))
			predictions_export = []  # 收集导出的预测
			for i in range(count):
				img, tgt = ds[i]
				boxes_cxcywh = tgt.get('boxes')
				labels = tgt.get('labels')
				conf = tgt.get('cls_confidence', None)
				# 尝试获取文件名（兼容 Subset -> underlying 映射）
				try:
					if hasattr(ds, 'indices'):
						src_idx = ds.indices[i]
					else:
						src_idx = i
					img_id = getattr(underlying, 'idx_to_img_id', [None]*len(underlying))[src_idx]
					file_name = underlying.img_info[img_id]['file_name'] if img_id is not None else f"sample_{i:03d}.jpg"
				except Exception:
					file_name = f"sample_{i:03d}.jpg"
				if boxes_cxcywh is None or (hasattr(boxes_cxcywh, 'numel') and boxes_cxcywh.numel() == 0):
					# 无标注，直接保存原图与预测
					with torch.no_grad():
						outputs = model(img.unsqueeze(0).to(device))
						preds = decode_and_nms(outputs, score_thresh=viz_thr, nms_thresh=0.4, obj_temp=1.2, cls_temp=1.5, score_alpha=0.6, class_agnostic=True)
						preds0 = preds[0].detach().cpu() if preds else torch.empty((0, 6))
						# 导出前夹紧坐标到图像尺寸
						if preds0.numel() > 0:
							H, W = (img.shape[1], img.shape[2]) if isinstance(img, torch.Tensor) else (None, None)
							if H is not None and W is not None:
								preds0[:, [0, 2]] = preds0[:, [0, 2]].clamp(0, W)
								preds0[:, [1, 3]] = preds0[:, [1, 3]].clamp(0, H)
						# 调试：获取最大分数（不设阈值，取 top1）
						preds_all = decode_and_nms(outputs, score_thresh=0.0, top_k=1)
						max_score = float(preds_all[0][:, 4].max().item()) if preds_all and preds_all[0].numel() > 0 else 0.0
					viz.show_image_with_predictions(img, preds0, save_path=str(save_dir / f"sample_{i:03d}.jpg"))
					# 记录导出
					predictions_export.append({
						'file_name': file_name,
						'predictions': preds0.tolist(),
						'max_score': max_score
					})
					continue

				boxes_xyxy = _to_xyxy(boxes_cxcywh.float())
				if conf is None:
					# 用 1.0 作为占位置信度
					conf = torch.ones((boxes_xyxy.shape[0],), dtype=torch.float32)

				# 组装 [cls, x1, y1, x2, y2, score]
				targets_vis = torch.cat([
					labels.view(-1, 1).float(),
					boxes_xyxy.float(),
					conf.view(-1, 1).float()
				], dim=1)

				# 计算预测并与 GT 一起绘制
				with torch.no_grad():
					outputs = model(img.unsqueeze(0).to(device))
					preds = decode_and_nms(outputs, score_thresh=viz_thr, nms_thresh=0.4, obj_temp=1.2, cls_temp=1.5, score_alpha=0.6, class_agnostic=True)
					preds0 = preds[0].detach().cpu() if preds else torch.empty((0, 6))
					# 导出前夹紧坐标到图像尺寸
					if preds0.numel() > 0:
						H, W = (img.shape[1], img.shape[2]) if isinstance(img, torch.Tensor) else (None, None)
						if H is not None and W is not None:
							preds0[:, [0, 2]] = preds0[:, [0, 2]].clamp(0, W)
							preds0[:, [1, 3]] = preds0[:, [1, 3]].clamp(0, H)
					# 调试：获取最大分数
					preds_all = decode_and_nms(outputs, score_thresh=0.0, top_k=1, nms_thresh=0.4, obj_temp=1.2, cls_temp=1.5, score_alpha=0.6, class_agnostic=True)
					max_score = float(preds_all[0][:, 4].max().item()) if preds_all and preds_all[0].numel() > 0 else 0.0

				viz.show_side_by_side_predictions_targets(
					img,
					targets_vis,
					preds0,
					score_threshold=viz_thr,
					save_path=str(save_dir / f"sample_{i:03d}.jpg")
				)

				# 记录导出
				predictions_export.append({
					'file_name': file_name,
					'predictions': preds0.tolist(),
					'max_score': max_score
				})

			# 保存预测 JSON
			try:
				import json
				pred_json = save_dir / "predictions.json"
				with pred_json.open('w', encoding='utf-8') as f:
					json.dump(predictions_export, f, ensure_ascii=False)
				print(f"预测结果已导出到: {pred_json}")
			except Exception as e:
				print(f"导出预测JSON失败: {e}")

			print(f"可视化结果已保存到: {save_dir}")
		except Exception as viz_e:
			print(f"可视化失败: {viz_e}")


if __name__ == "__main__":
	main()

