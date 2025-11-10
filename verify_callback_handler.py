"""
快速验证 CallbackHandler 实现
"""
from src.trainer.callback_handler import CallbackHandler
from src.trainer.base import Callback
from src.trainer.state import TrainerState


class TestCallback(Callback):
    """测试回调"""
    def __init__(self, name, priority=50):
        super().__init__(priority)
        self.name = name
        self.events = []
    
    def on_train_start(self, state, **kwargs):
        self.events.append(f"{self.name}: train_start")
        print(f"  ✓ {self.name} (优先级 {self.priority}): on_train_start")
    
    def on_epoch_end(self, state, **kwargs):
        self.events.append(f"{self.name}: epoch_end")
        print(f"  ✓ {self.name} (优先级 {self.priority}): on_epoch_end - Epoch {state.epoch}")


print("=" * 60)
print("测试 CallbackHandler 实现")
print("=" * 60)

# 测试 1: 基本功能
print("\n[测试 1] 基本事件触发")
print("-" * 60)
cb1 = TestCallback("回调1", priority=10)
cb2 = TestCallback("回调2", priority=20)
cb3 = TestCallback("回调3", priority=30)

handler = CallbackHandler([cb3, cb1, cb2])  # 乱序传入
state = TrainerState(epoch=0)

print("触发 on_train_start:")
handler.on_train_start(state)

print("\n触发 on_epoch_end:")
state.epoch = 1
handler.on_epoch_end(state)

assert len(cb1.events) == 2
assert len(cb2.events) == 2
assert len(cb3.events) == 2
print("\n✅ 测试 1 通过: 所有回调都被触发")


# 测试 2: 优先级排序
print("\n[测试 2] 优先级排序")
print("-" * 60)
assert handler.callbacks[0].priority == 10
assert handler.callbacks[1].priority == 20
assert handler.callbacks[2].priority == 30
print("回调优先级顺序:")
for i, cb in enumerate(handler.callbacks):
    print(f"  {i+1}. {cb.name} - 优先级 {cb.priority}")
print("✅ 测试 2 通过: 回调按优先级正确排序")


# 测试 3: 禁用回调
print("\n[测试 3] 禁用回调")
print("-" * 60)
cb_disabled = TestCallback("禁用回调", priority=15)
cb_enabled = TestCallback("启用回调", priority=25)
cb_disabled.disable()

handler2 = CallbackHandler([cb_disabled, cb_enabled])
state2 = TrainerState(epoch=0)

print("触发 on_train_start (一个回调被禁用):")
handler2.on_train_start(state2)

assert len(cb_enabled.events) == 1
assert len(cb_disabled.events) == 0
print("✅ 测试 3 通过: 禁用的回调不被执行")


# 测试 4: 动态添加回调
print("\n[测试 4] 动态添加回调")
print("-" * 60)
cb_new = TestCallback("新回调", priority=5)
handler.add_callback(cb_new)

print(f"添加新回调后，总回调数: {len(handler.callbacks)}")
print("新的优先级顺序:")
for i, cb in enumerate(handler.callbacks):
    print(f"  {i+1}. {cb.name} - 优先级 {cb.priority}")

assert len(handler.callbacks) == 4
assert handler.callbacks[0].priority == 5  # 新回调优先级最高
print("✅ 测试 4 通过: 动态添加回调成功并重新排序")


# 测试 5: 异常处理
print("\n[测试 5] 异常处理")
print("-" * 60)

class ErrorCallback(Callback):
    def on_train_start(self, state, **kwargs):
        raise RuntimeError("故意抛出的异常")

cb_error = ErrorCallback(priority=15)
cb_normal = TestCallback("正常回调", priority=20)

handler3 = CallbackHandler([cb_error, cb_normal])
state3 = TrainerState(epoch=0)

print("触发 on_train_start (包含会抛异常的回调):")
handler3.on_train_start(state3)

assert len(cb_normal.events) == 1  # 正常回调应该执行
print("✅ 测试 5 通过: 异常不会中断其他回调")


print("\n" + "=" * 60)
print("✅ 所有测试通过！CallbackHandler 实现正确")
print("=" * 60)
