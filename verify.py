"""不连接外部设备的 CPU 回归验证，小模型和轨迹数据仅用于验收计算口径。"""
from pathlib import Path  # 读取独立发布物。
import tempfile  # 隔离测试存档。
from types import SimpleNamespace  # 纯张量测试的轻量批次。
import torch  # 验证实际的 autograd 和 AdamW。
from bvb import actor_loss, prepare, vector  # 直接调用生产实现。


def sample(modes, step, actual=False):  # 生成有两种不同动作长度、含 padding 的轨迹。
    ids, vectors, masks = [], [], []  # 保留轨迹身份及逐轮掩码。
    for i, mode in enumerate(modes):  # 每条购物按一到三行提供给训练入口。
        for r in range(1 + i % 3):  # 偶数、奇数尾批都可能出现。
            ids.append(f"{step}-{i}")  # 同一购物的动作共享 ID。
            vectors.append(mode)  # 与真实 gather 一致的非张量字段。
            masks.append([1,1,1,1,int(r != 0)])  # 前两个位置为提示，后三位属于回复。
    attention = torch.tensor(masks)  # 数据按行对齐。
    responses = torch.ones((len(ids), 3), dtype=torch.long)  # 微型动作词序列。
    tensors = dict(attention_mask=attention, responses=responses, input_ids=attention.clone(), position_ids=attention.cumsum(-1), old_log_probs=torch.full(responses.shape, -step/200))  # 令出生策略可从旧概率反推。
    extra = dict(uid=[int(u.split("-")[1])//8 for u in ids],traj_uid=ids, bvb_mode=vectors, bvb_score=[0.5]*len(ids), bvb_won=[0]*len(ids))  # 原始结果与成员使用区分。
    return SimpleNamespace(batch=tensors, non_tensor_batch=extra)  # 只用数据协议中的两个字段。


def objective(data, parameter, part):  # 同一个目标可整批或按物理微批计算。
    old = data["old_log_probs"][part]  # 每条使用更新前冻结的 actor 概率。
    mask = data["attention_mask"][part,-old.shape[1]:]  # 只计有效模型动作。
    feature = 1 + old + data["advantages"][part].sign() * 0.2  # 不同轨迹产生可区分的梯度。
    return actor_loss(old + feature*parameter, old, data["advantages"][part], mask, data["bvb_weight"][part], 0.2)  # 调用实际 PPO 裁剪和全局分母。


def check(actual):  # 验收端到端语义，不以 GPU 的运行情况代替证明。
    ev=dict(goal_identity="x",purchase_completed=True,r_type=1,attribute_results=[{"matched":True}],option_results=[],price_constraint_satisfied=True)  # 无选项但购物满分。
    for hits, expected in ((0,252),(1,252),(2,254),(3,254),(4,255)):  # 四动作半数与全数阈值边界。
        infos=[dict(is_action_valid=(i<hits)) for i in range(4)]  # 整段动作的实际输入。
        infos[-1]["task_evidence"]=ev  # 只在终局读取证据。
        assert vector(infos,True,"x")==expected and vector(infos,True,"wrong")==-1  # 校验串题拦截。
        assert vector(infos,False,"x")==expected%4  # 未购买时过程位保留。
    mixed = sample([1,2,-1],1,actual)  # 包括一个缺失向量的三轮轨迹。
    _, length_stats = prepare(mixed,1)  # 统计包含所有真实购物。
    assert abs(length_stats["tokens_per_attempt"]-(2+2.5+8/3)/3)<1e-9  # 每条购物的平均动作长度平权。
    assert "bit9" not in length_stats and "retained_mask" not in length_stats and "bit8" in length_stats  # 八维运行只发布实际使用的诊断。
    assert vector([{}],False,"x")==-1  # 缺动作证据不能伪造 0。
    assert vector([],False,"x")==-1  # 无动作时格式位也未知。
    for key in ("r_type","price_constraint_satisfied"):  # 终局存在但字段缺失的购买仍不可分组。
        assert vector([dict(is_action_valid=True,task_evidence={**ev,key:None})],True,"x")==-1  # 不能凭其他满分位推断这一位。
    batch=sample([6]*3+[1]+[4]*2+[0]*2+[4]*8+[1,2]*4,4,actual)  # 第一组混合、第二组相同、第三组全不可比。
    data,stats=prepare(batch,4)  # 生产入口按真实分组 ID 隔离。
    assert stats["uses"]==24 and stats["groups"]==3 and stats["zero_adv_groups"]==2 and stats["group_size"]==8  # 零优势组也只使用一次。
    from collections import Counter  # 按采样身份逐条检查正负与全动作行。
    for i,uid in enumerate(batch.non_tensor_batch["traj_uid"]):batch.batch["input_ids"][i,0]=int(uid.split("-")[1])  # 行序打乱后仍能核对来源。
    data,stats=prepare(batch,4)  # 相同向量在不同题可拥有不同优势。
    expected=[0.5]*4+[-0.5]*4+[0.0]*16  # 三组分别手算，均值按成员数。
    original=Counter(batch.batch["input_ids"][:,0].tolist())  # 原始有效动作行计数。
    assert Counter(data["input_ids"][:,0].tolist())==original  # 每一行恰好进入一次。
    for tag,values in zip(data["input_ids"][:,0],data["advantages"]):assert (values==expected[int(tag)]).all()  # 同一 rollout 所有动作继承同一优势。
    param=torch.tensor(0.08,requires_grad=True)  # 固定参数点比对物理切分。
    full=objective(data,param,slice(None))  # 直接全批目标。
    rawgrad=torch.autograd.grad(full,param)[0]  # 全批参考导数。
    split=sum(objective(data,param,slice(i,i+2)) for i in range(0,len(data["responses"]),2))  # 每微批 2 行。
    grad=torch.autograd.grad(split,param)[0]  # 与全批共用同一参数点。
    torch.testing.assert_close(split,full)  # 逐微批损失和相同。
    torch.testing.assert_close(rawgrad,grad)  # 梯度也相同。
    mask=data["attention_mask"][:,-3:]  # 固定分母后，每次使用拼回一份。
    torch.testing.assert_close((mask*data["bvb_weight"]).sum(),torch.tensor(1.0))  # 全部名义权重之和为 1。
    def simulate(folder, cut=None):  # 走真实 PyTorch 优化器、真实分组和断点恢复。
        p=torch.nn.Parameter(torch.tensor(0.02))  # 小标量 actor。
        optimizer=torch.optim.AdamW([p],lr=0.0001)  # 真实一阶、二阶动量。
        for step in range(1,151):  # 对齐部署目标的 trainer 轮数。
            modes=[9] if step%5==0 else [0,1,3,5,7]  # 保证包含跨存档等待的单模式轮。
            tensors,stats=prepare(sample(modes,step,actual),step)  # 生产同一路径。
            if tensors:  # 空图继续进入本步存档边界。
                n=len(tensors["responses"])  # 按动作行拆分。
                for start in range(0,n,64):  # 真实优化步。
                    optimizer.zero_grad()  # 只在真实优化边界重置。
                    for i in range(start,min(start+64,n),2):objective(tensors,p,slice(i,i+2)).backward()  # 单微批两行。
                    optimizer.step()  # 单 minibatch 一次更新。
            if step%5==0:  # 验证存档里包含模型和优化器。
                path=folder/f"step{step}.pt"  # 隔离的本地验收文件。
                torch.save(dict(value=p.detach(),optim=optimizer.state_dict()),path)  # 冻结 CPU 测试对象。
                if cut==step:  # 模拟销毁并恢复对象。
                    snapshot=torch.load(path,weights_only=False)  # 仅加载本测试生成的文件。
                    p=torch.nn.Parameter(snapshot["value"])  # 新的模型对象。
                    optimizer=torch.optim.AdamW([p],lr=0.0001)  # 新的优化器接受已保存动量。
                    optimizer.load_state_dict(snapshot["optim"])  # 加载全部 AdamW 状态。
        return p.detach(),optimizer.state[p]["exp_avg_sq"]  # 同时核验模型和优化器演进。
    with tempfile.TemporaryDirectory() as folder:  # 测试文件与部署存档严格隔离。
        ref=simulate(Path(folder)); resumed=simulate(Path(folder),75)  # 第 75 步完整恢复。
        for x,y in zip(ref,resumed):torch.testing.assert_close(x,y,rtol=0,atol=0)  # 逐值完全一致。
    print("PASS: vector, same-question dominance, zero-advantage groups, frozen logp, split-gradient, 150 CPU steps, step-75 AdamW resume",flush=True)  # 清楚标示测试环境。


if __name__ == "__main__":  # 仅显式执行时运行 CPU 检查。
    check(False)  # 复用轻量数据协议，不依赖训练框架或 GPU。
