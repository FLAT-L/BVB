"""用真实 prepare 入口展示同题八条完整轨迹的 BVB 优势。"""
from bvb import prepare  # 调用公开算法，不另写一份分组逻辑。
from verify import sample  # 复用 CPU 检查的数据载体。

if __name__ == '__main__':  # 导入本文件时不启动测试或训练。
    modes = [0, 0, 0, 0, 1, 1, 3, 7]  # 八位适配器中展示最低三位的变化。
    tensors, metrics = prepare(sample(modes, 1), 1)  # 八条轨迹共享同一个初始输入组。
    offset = 0  # 记录每条完整轨迹的第一行动作位置。
    for i, mode in enumerate(modes):  # 样本函数为每条轨迹生成一至三行动作。
        print(f'{mode:03b}  advantage={tensors["advantages"][offset, 0].item():+.3f}')  # 每条轨迹的所有行使用同一优势。
        offset += 1 + i % 3  # 跳过该轨迹的全部动作行。
    print(f'rollouts={int(metrics["uses"])}, groups={int(metrics["groups"])}')  # 明确完整轨迹与题组的计数。
