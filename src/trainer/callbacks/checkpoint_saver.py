from pathlib import Path
from typing import Optional

from ..base import Callback
from ..checkpoint import CheckpointHandler


class CheckpointSaver(Callback):
    """
    在训练过程中保存检查点：
    - 训练结束时必定保存一次（默认文件名: last.pt 或配置的 filename）
    - 可选：每个 epoch 结束时也保存（save_every_epoch=True）

    保存内容：
    - model_state_dict, optimizer_state_dict, lr_scheduler_state_dict（若存在）
    - trainer_state（epoch、global_step 等）
    """

    def __init__(
        self,
        save_dir: str = "outputs/checkpoints",
        filename: Optional[str] = None,
        save_every_epoch: bool = False,
        priority: int = 50,
    ):
        super().__init__(priority=priority)
        self.save_dir = Path(save_dir)
        self.filename = filename  # 若为 None，则使用 'last.pt'
        self.save_every_epoch = bool(save_every_epoch)

    def _build_state(self, training_loop, state):
        checkpoint = {
            'model_state_dict': getattr(training_loop.model, 'state_dict')(),
            'trainer_state': state.to_dict() if hasattr(state, 'to_dict') else None,
        }
        # 可选项
        if getattr(training_loop, 'optimizer', None) is not None:
            checkpoint['optimizer_state_dict'] = training_loop.optimizer.state_dict()
        if getattr(training_loop, 'lr_scheduler', None) is not None:
            checkpoint['lr_scheduler_state_dict'] = training_loop.lr_scheduler.state_dict()
        return checkpoint

    def on_epoch_end(self, state, **kwargs):
        if not self.save_every_epoch:
            return
        training_loop = kwargs.get('training_loop')
        if training_loop is None:
            return
        ckpt = self._build_state(training_loop, state)
        fname = self.filename or 'last.pt'
        # 若按 epoch 保存，则在文件名中加入 epoch 序号
        stem, ext = Path(fname).stem, Path(fname).suffix or '.pt'
        epoch_name = f"{stem}_epoch{state.epoch:04d}{ext}"
        path = self.save_dir / epoch_name
        CheckpointHandler.save(ckpt, str(path))
        try:
            print(f"已保存检查点: {path}")
        except Exception:
            pass

    def on_train_end(self, state, **kwargs):
        training_loop = kwargs.get('training_loop')
        if training_loop is None:
            return
        ckpt = self._build_state(training_loop, state)
        fname = self.filename or 'last.pt'
        path = self.save_dir / fname
        CheckpointHandler.save(ckpt, str(path))
        try:
            print(f"训练结束，已保存最终检查点: {path}")
        except Exception:
            pass
