import torch
"""
训练循环实现 (框架)

设计模式：模板方法模式 (Template Method Pattern)
职责：定义训练循环的标准流程，子类可以自定义特定步骤
"""
from abc import ABC, abstractmethod
from typing import Dict, Any
from .state import TrainerState


class TrainingLoop(ABC):
    """
    训练循环的抽象基类。
    
    职责：
    - 定义训练一个 epoch 的标准流程
    - 执行前向传播、损失计算、反向传播、参数更新
    
    扩展点：
    - train_step(): 子类实现具体的训练步骤
    - before_epoch(): 在 epoch 开始前的钩子方法
    - after_epoch(): 在 epoch 结束后的钩子方法
    """
    
    @abstractmethod
    def train_step(self, batch: Any, state: TrainerState) -> Dict[str, float]:
        """
        执行一个训练步骤。
        
        Args:
            batch: 一个批次的数据 (images, targets)
            state: 当前训练状态
        
        Returns:
            Dict[str, float]: 包含 'loss' 和其他指标的字典
        """
        pass
    
    def train_one_epoch(self, state: TrainerState) -> Dict[str, float]:
        """
        训练一个 epoch (模板方法)。
        
        定义了训练流程的骨架：
        1. before_epoch() - 准备工作
        2. 遍历数据集，执行 train_step()
        3. after_epoch() - 清理和总结
        
        Returns:
            Dict[str, float]: Epoch 级别的指标
        """
        pass
    
    def before_epoch(self, state: TrainerState):
        """在 epoch 开始前调用，用于初始化"""
        pass
    
    def after_epoch(self, state: TrainerState, epoch_metrics: Dict[str, float]):
        """
        在 epoch 结束后调用，用于学习率调度等。
        
        Args:
            state: 当前训练状态
            epoch_metrics: Epoch 级别的指标
        """
        # 更新学习率
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        
        # 更新状态中的指标
        state.metrics.update(epoch_metrics)


class StandardTrainingLoop(TrainingLoop):
    """
    标准训练循环实现。
    
    适用于单 GPU、全精度训练的场景。
    支持：
    - 标准的前向/反向传播
    - 可选的梯度裁剪
    - 学习率调度
    - 可选的混合精度训练 (AMP)
    """
    
    def __init__(self, model, optimizer, loss_fn, train_loader, device, 
                 val_loader=None, lr_scheduler=None, loss_weight_scheduler=None, 
                 use_amp=False, **kwargs):
        """
        初始化标准训练循环。
        
        Args:
            model: 训练的模型
            optimizer: 优化器
            loss_fn: 损失函数
            train_loader: 训练数据加载器
            device: 训练设备
            val_loader: 验证数据加载器 (可选)
            lr_scheduler: 学习率调度器 (可选)
            loss_weight_scheduler: 损失权重调度器 (可选)
            use_amp: 是否启用混合精度训练 (可选)
            **kwargs: 其他参数
        """
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.device = device
        self.val_loader = val_loader
        self.lr_scheduler = lr_scheduler
        self.loss_weight_scheduler = loss_weight_scheduler
        self.use_amp = use_amp
        # 学习率调度步进方式：'epoch' 或 'step'（默认按 epoch 调度）
        self.scheduler_step_on = kwargs.get('scheduler_step_on', 'epoch')
        # 标记当前 epoch 内是否发生过优化器步进
        self._optimizer_stepped_in_epoch = False
        # 可选：每个 epoch 限制最大步数，避免长时间无输出“像卡住”
        self.max_steps_per_epoch = kwargs.get('max_steps_per_epoch')
        # 可选：批次打印频率
        self.print_freq = kwargs.get('print_freq', 50)
        # 梯度范数记录/裁剪配置
        self.log_grad_norm = kwargs.get('log_grad_norm', False)
        self.max_grad_norm = kwargs.get('clip_grad_norm', None)
        # 可选：只在前若干 global_step 内启用梯度裁剪，之后自动关闭（避免长期被“顶着剪”影响收敛）
        self.clip_grad_until_step = kwargs.get('clip_grad_until_step', None)
        self.grad_norm_type = kwargs.get('grad_norm_type', 2.0)
        # 线性 warmup（按全局 step 计数）
        self.warmup_steps = kwargs.get('warmup_steps', 0)
        self.warmup_factor = kwargs.get('warmup_factor', 0.0)  # 起始学习率相对基准的倍数，如 0.1
        # 记录基础学习率，便于按倍数调整
        self.base_lrs = [pg.get('lr', 0.0) for pg in self.optimizer.param_groups]

        if self.use_amp:
            if self.device.type != 'cuda':
                raise RuntimeError("混合精度训练需要 CUDA 设备，但当前配置的设备是 CPU。")
            self.scaler = torch.amp.GradScaler('cuda')
        else:
            self.scaler = None
    
    def train_step(self, batch: Any, state: TrainerState) -> Dict[str, float]:
        """
        执行一个标准训练步骤。
        
        流程：
        1. 将数据移动到设备
        2. (可选AMP) 前向传播
        3. 计算损失
        4. (可选AMP) 反向传播
        5. (可选AMP) 优化器更新
        
        Args:
            batch: 一个批次的数据 (images, targets)
            state: 当前训练状态
        
        Returns:
            Dict[str, float]: 包含 'loss' 和其他指标的字典
        """
        # 如果损失支持感知全局 step，则传入（用于如 L1 延迟启用等门控）
        if hasattr(self.loss_fn, 'set_global_step'):
            try:
                self.loss_fn.set_global_step(state.global_step)
            except Exception:
                pass

        # 将数据移动到设备
        images, targets = batch
        images = images.to(self.device)
        if isinstance(targets, dict):
            targets = {k: v.to(self.device) if hasattr(v, 'to') else v 
                      for k, v in targets.items()}
        else:
            targets = targets.to(self.device)
        
        self.model.train()

        # 如果配置了 warmup，则按 global_step 调整当前 step 的学习率
        if self.warmup_steps and state.global_step <= self.warmup_steps:
            self._update_lr_with_warmup(state.global_step)

        with torch.amp.autocast('cuda', enabled=self.use_amp):
            outputs = self.model(images)
            loss_out = self.loss_fn(outputs, targets)

            # 将输出拆分为 total 和分量，便于权重与求和逻辑
            has_total = isinstance(loss_out, dict) and ('total_loss' in loss_out)
            if has_total:
                total_from_loss = loss_out['total_loss']
                components = {k: v for k, v in loss_out.items() if k != 'total_loss'}
            else:
                total_from_loss = None
                components = dict(loss_out) if isinstance(loss_out, dict) else {}

            # 如果有损失权重调度器，则只对分量应用权重并重新汇总
            if self.loss_weight_scheduler and components:
                weights = self.loss_weight_scheduler.get_weights(state.epoch, state.global_step)
                weighted_components = {k: components[k] * weights.get(k, 1.0) for k in components}
                loss = sum(weighted_components.values())
                loss_dict = {**weighted_components, 'total_loss': loss}
            else:
                # 无调度器：优先使用损失内部给出的 total；否则对所有值求和
                if has_total and total_from_loss is not None:
                    loss = total_from_loss
                    loss_dict = dict(loss_out)
                else:
                    # 没有 total，则把全部项相加作为最终损失
                    loss = sum(loss_out.values()) if isinstance(loss_out, dict) else loss_out
                    loss_dict = dict(loss_out) if isinstance(loss_out, dict) else {'total_loss': loss}

        # 非有限损失保护（NaN/Inf）：跳过该步优化，返回指标用于排查
        if not torch.isfinite(loss):
            self.optimizer.zero_grad(set_to_none=True)
            metrics = {'loss': float('nan'), 'nonfinite_loss': 1.0}
            if isinstance(loss_dict, dict):
                try:
                    metrics.update({k: (float(v.detach().item()) if hasattr(v, 'detach') else float(v))
                                   for k, v in loss_dict.items() if k != 'total_loss'})
                except Exception:
                    pass
            return metrics

        grad_norm_val = None
        grad_norm_post = None
        if self.use_amp:
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            # 需要记录或裁剪梯度时，先反缩放再计算/裁剪
            if self.log_grad_norm or (self.max_grad_norm is not None):
                self.scaler.unscale_(self.optimizer)
                # 清理非有限梯度，避免 nan 传播
                self._sanitize_grads(self.model.parameters())
                grad_norm_val = self._compute_grad_norm(self.model.parameters(), self.grad_norm_type)
                if self.max_grad_norm is not None and (self.clip_grad_until_step is None or state.global_step <= self.clip_grad_until_step):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm, norm_type=self.grad_norm_type)
                if self.log_grad_norm:
                    grad_norm_post = self._compute_grad_norm(self.model.parameters(), self.grad_norm_type)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            # 标记本 epoch 内已发生优化器步进
            self._optimizer_stepped_in_epoch = True
            # 若配置为按步调度，需确保在优化器步进之后调用 lr_scheduler.step()
            if self.lr_scheduler is not None and self.scheduler_step_on == 'step':
                try:
                    self.lr_scheduler.step()
                except Exception:
                    pass
        else:
            self.optimizer.zero_grad()
            loss.backward()
            if self.log_grad_norm or (self.max_grad_norm is not None):
                self._sanitize_grads(self.model.parameters())
                grad_norm_val = self._compute_grad_norm(self.model.parameters(), self.grad_norm_type)
                if self.max_grad_norm is not None and (self.clip_grad_until_step is None or state.global_step <= self.clip_grad_until_step):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm, norm_type=self.grad_norm_type)
                if self.log_grad_norm:
                    grad_norm_post = self._compute_grad_norm(self.model.parameters(), self.grad_norm_type)
            self.optimizer.step()
            # 标记本 epoch 内已发生优化器步进
            self._optimizer_stepped_in_epoch = True
            # 若配置为按步调度，需确保在优化器步进之后调用 lr_scheduler.step()
            if self.lr_scheduler is not None and self.scheduler_step_on == 'step':
                try:
                    self.lr_scheduler.step()
                except Exception:
                    pass
        
        # 返回指标
        metrics = {'loss': loss.item()}
        if isinstance(loss_dict, dict):
            # 记录分量（不重复 total_loss），方便观察各项
            metrics.update({k: (v.item() if hasattr(v, 'item') else v)
                           for k, v in loss_dict.items() if k != 'total_loss'})
        if self.log_grad_norm and (grad_norm_val is not None):
            # 仅在启用记录时添加，以免无谓开销
            try:
                metrics['grad_norm'] = float(grad_norm_val)
            except Exception:
                pass
        if self.log_grad_norm and (grad_norm_post is not None):
            try:
                metrics['grad_norm_clipped'] = float(grad_norm_post)
            except Exception:
                pass
        
        return metrics
    
    def before_epoch(self, state: TrainerState):
        """在 epoch 开始前重置优化器步进标志。"""
        self._optimizer_stepped_in_epoch = False
        # 保持与基类接口一致
        try:
            return super().before_epoch(state)
        except Exception:
            return None

    def after_epoch(self, state: TrainerState, epoch_metrics: Dict[str, float]):
        """在 epoch 结束后进行按-epoch 学习率调度，并更新指标。"""
        # 仅当配置为按 epoch 调度，且本 epoch 内发生过优化器步进时才调用 scheduler.step()
        if getattr(self, 'lr_scheduler', None) is not None and self.scheduler_step_on == 'epoch':
            if self._optimizer_stepped_in_epoch:
                try:
                    self.lr_scheduler.step()
                except Exception:
                    pass
            # 未发生优化器步进则跳过，以避免顺序警告
        # 更新指标
        state.metrics.update(epoch_metrics)
    
    def train_one_epoch(self, state: TrainerState) -> Dict[str, float]:
        """
        训练一个完整的 epoch。
        
        流程：
        1. 调用 before_epoch() 钩子
        2. 遍历训练数据，执行 train_step()
        3. 累积和平均所有指标
        4. 调用 after_epoch() 钩子
        
        Args:
            state: 当前训练状态
        
        Returns:
            Dict[str, float]: Epoch 级别的平均指标
        """
        # Epoch 开始前的准备
        self.before_epoch(state)
        
        # 累积指标
        from collections import defaultdict
        epoch_metrics = defaultdict(float)
        num_batches = 0
        
        # 遍历数据集
        for batch_idx, batch in enumerate(self.train_loader):
            # 更新 batch 索引和全局步数
            state.batch_idx = batch_idx
            state.global_step += 1
            
            # 执行训练步骤
            batch_metrics = self.train_step(batch, state)
            
            # 累积指标
            for k, v in batch_metrics.items():
                epoch_metrics[k] += v
            num_batches += 1

            # 打印进度，防止用户误以为“卡住”
            if self.print_freq and (batch_idx % self.print_freq == 0):
                try:
                    loss_val = float(batch_metrics.get('loss', 0.0))
                except Exception:
                    loss_val = 0.0
                # 组件损失（若存在）
                comp = []
                for k in ('loss_cls', 'loss_obj', 'loss_iou', 'num_fg', 'pos_per_img'):
                    if k in batch_metrics:
                        try:
                            val = float(batch_metrics[k])
                            # 对于计数类指标，保留整数/一位小数更直观
                            if k in ('num_fg',):
                                comp.append(f"{k}={int(val)}")
                            elif k in ('pos_per_img',):
                                comp.append(f"{k}={val:.1f}")
                            else:
                                comp.append(f"{k.split('_')[-1]}={val:.3f}")
                        except Exception:
                            pass
                comp_str = (" | " + ", ".join(comp)) if comp else ""
                # 可选地打印梯度范数
                if 'grad_norm' in batch_metrics:
                    try:
                        gnorm = float(batch_metrics['grad_norm'])
                        gnorm_c = batch_metrics.get('grad_norm_clipped', None)
                        if gnorm_c is not None:
                            gnorm_c = float(gnorm_c)
                            print(f"  [epoch {state.epoch} | step {batch_idx}] loss={loss_val:.4f}{comp_str} | gnorm={gnorm:.2f} -> {gnorm_c:.2f}")
                        else:
                            print(f"  [epoch {state.epoch} | step {batch_idx}] loss={loss_val:.4f}{comp_str} | gnorm={gnorm:.2f}")
                    except Exception:
                        print(f"  [epoch {state.epoch} | step {batch_idx}] loss={loss_val:.4f}{comp_str}")
                else:
                    print(f"  [epoch {state.epoch} | step {batch_idx}] loss={loss_val:.4f}{comp_str}")

            # 如果设置了每个 epoch 的最大步数，达到后提前结束该 epoch
            if self.max_steps_per_epoch is not None and (batch_idx + 1) >= self.max_steps_per_epoch:
                break
        
        # 计算平均指标
        avg_metrics = {k: v / num_batches for k, v in epoch_metrics.items()}
        
        # Epoch 结束后的处理
        self.after_epoch(state, avg_metrics)
        
        return avg_metrics

    @staticmethod
    def _compute_grad_norm(parameters, norm_type: float = 2.0) -> float:
        """计算全局梯度范数。
        等价于 clip_grad_norm_ 返回的总范数，但不修改梯度。
        """
        if isinstance(parameters, torch.Tensor):
            parameters = [parameters]
        params = [p for p in parameters if p.grad is not None]
        if len(params) == 0:
            return 0.0
        device = params[0].grad.device
        if norm_type == float('inf'):
            total = max(p.grad.detach().abs().max().to(device) for p in params)
            return float(total.item())
        else:
            norms = torch.stack([p.grad.detach().norm(norm_type).to(device) for p in params])
            total = torch.norm(norms, norm_type)
            return float(total.item())

    def _update_lr_with_warmup(self, global_step: int):
        """线性 warmup：将当前学习率设置为 base_lr 与 warmup_factor 的线性插值。
        当 global_step > warmup_steps 时，自动恢复到 base_lr。
        """
        if self.warmup_steps <= 0:
            return
        if global_step <= self.warmup_steps:
            # 从 warmup_factor -> 1.0 线性过渡
            alpha = float(global_step) / float(max(1, self.warmup_steps))
            mult = self.warmup_factor + (1.0 - self.warmup_factor) * alpha
            for pg, base in zip(self.optimizer.param_groups, self.base_lrs):
                pg['lr'] = base * mult
        elif global_step == self.warmup_steps + 1:
            # warmup 结束，恢复到基准学习率
            for pg, base in zip(self.optimizer.param_groups, self.base_lrs):
                pg['lr'] = base
        else:
            return

    @staticmethod
    def _sanitize_grads(parameters):
        """将参数梯度中的 NaN/Inf 就地替换为 0，避免异常传播。"""
        for p in parameters:
            if p.grad is not None:
                # nan -> 0, +inf -> 0, -inf -> 0
                p.grad.data.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)


class DistributedTrainingLoop(TrainingLoop):
    """
    分布式训练循环。
    
    支持多 GPU、多节点训练。
    需要配合 DDP (DistributedDataParallel) 使用。
    """
    pass
