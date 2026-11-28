"""WebShop 八位结果、同题组无父奖励和整条购物轨迹的平权损失。"""
import gzip, json, logging, os  # 将原始购物和训练标签压缩归档。
from pathlib import Path  # 为每步归档定位目录。
from collections import defaultdict  # 分别统计入围人数与候选模式。
import torch  # CPU 暂存轨迹，actor 用相同算子反传。

FIELDS = ("responses", "input_ids", "position_ids", "attention_mask", "old_log_probs")  # 每条轨迹保留训练张量与 actor 重算的旧概率。


def thresholds(hits, total):  # ≥50% 和 ≥100%，空要求按全部满足。
    return (int(2 * hits >= total), int(hits == total))  # 整数比较精确处理半数边界。


def vector(infos, done, goal_id):  # 接收一个槽位的真实有效动作，排除终局后的占位行。
    if not infos:  # 没有实际动作时，合法动作比例没有分母。
        return -1  # 与缺失评分证据使用同一标记。
    terminal = infos[-1]  # 终局证据与原环境分数来自同一调用。
    if any(info.get("is_action_valid") is None for info in infos):  # 未知动作条件保留为缺失样本。
        return -1  # 负数仅为缺失标志，不进入图。
    action = thresholds(sum(bool(i["is_action_valid"]) for i in infos), len(infos))  # 跨动作行按轮计数。
    evidence = terminal.get("task_evidence")  # 原评分器直接输出证据。
    if not done:  # 到达交互上限，尚未购买。
        bits = (0,) * 6 + action  # 保留过程中已知的格式条件。
    else:  # 真实购买需要完整证据。
        if not evidence or not goal_id or evidence.get("goal_identity") != goal_id or not evidence.get("purchase_completed"):  # 自动重置后不能串题。
            return -1  # 不能由满分猜测缺失项。
        try:  # 字段缺失的购买单独计数，合法的空选项列表仍是已知。
            attributes, options = evidence["attribute_results"], evidence["option_results"]  # 读取逐项命中。
            if evidence["r_type"] not in (0, 0.1, 0.5, 1) or type(evidence["price_constraint_satisfied"]) is not bool:  # 证据不完整须与真实失败分开。
                return -1  # 保留缺失标志。
            bits = (int(evidence["r_type"] == 1),)  # 原商品类型满档。
            for items in (attributes, options):  # 属性、选项分别保留两档。
                if any(type(item["matched"]) is not bool for item in items):  # 未知标记不能算失败。
                    return -1  # 该样本缺失。
                bits += thresholds(sum(item["matched"] for item in items), len(items))  # 计算两位。
            bits += (int(evidence["price_constraint_satisfied"]),) + action  # 价格与动作位。
        except (KeyError, TypeError, ValueError):  # 实验能继续记录其他已核验样本。
            return -1  # 计入缺失。
    return sum(bit << (7 - i) for i, bit in enumerate(bits))  # 按报告从高到低编码八位。


def actor_loss(logp, old, adv, mask, weight, epsilon, entropy=None, entropy_coef=0):  # 每条成员出现一份权重。
    ratio = torch.exp((logp.float() - old.float()).masked_fill(~mask.bool(), 0))  # 消除 padding 的无意义概率差。
    gain = torch.minimum(ratio * adv, ratio.clamp(1-epsilon, 1+epsilon) * adv)  # 理论定义的逐 token PPO 裁剪。
    losses = -gain if entropy is None else -gain - entropy_coef * entropy  # 保留原 actor 的可选熵项，KL 为零。
    return (losses.masked_fill(~mask.bool(), 0) * weight).sum()  # 权重已含整条轨迹长度及本轮实际使用总数。


def save_rollouts(split, step, rows):  # 归档当前批的有效轨迹或按相同轨迹 ID 关联的训练标签。
    root = os.environ.get("BVB_ROLLOUT_DIR")  # 仅正式运行启用。
    if not root or not rows:  # 单元测试及空批无需建立文件。
        return  # 归档不决定训练行为。
    try:  # 旁路写入失败只记录告警。
        folder = Path(root) / split / f"step_{step:04d}"  # 训练、验证与重跑分批独立存放。
        folder.mkdir(parents=True, exist_ok=True)  # 复用同一步的验证子批目录。
        dest = folder / (str(rows[0]["traj_uid"]) + ".jsonl.gz")  # 每个采集批标识独立，不覆盖重跑。
        tmp = dest.with_suffix(".part")  # 读者只见已经完整关闭的 gzip。
        with gzip.open(tmp, "wt", compresslevel=1, encoding="utf-8") as stream:  # 只持有一条序列化后的文本。
            for row in rows:  # 每行一条完整购物或训练标签。
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")  # 保留全部真实动作与中文输出。
        tmp.replace(dest)  # 原子发布。
    except (OSError, ValueError, TypeError) as error:  # 归档故障不干预优化器。
        logging.warning("BVB rollout archive %s step %s: %s", split, step, error)  # 记录可定位的事件。


def prepare(batch, step):  # 一次只处理本轮原生 GRPO 购物组。
    rows = defaultdict(list)  # 完整购物 ID 对应该购物的所有有效动作行。
    for i, uid in enumerate(batch.non_tensor_batch["traj_uid"]):  # 动作行可以交错到达。
        rows[uid].append(i)  # 记住原始动作次序。
    groups = defaultdict(list)  # 原采样器的 uid 标识一道题的八条独立购物轨迹。
    modes, scores, wins = [], [], []  # 任务指标按完整购物计数。
    for uid, indices in rows.items():  # 同一购物只判一次父子关系。
        first = indices[0]  # 采集器已把整条轨迹的结果广播到所有动作行。
        meta = batch.non_tensor_batch  # uid 和 traj_uid 有不同含义。
        mode = int(meta["bvb_mode"][first])  # 二值向量的整数编码，负数代表采集证据缺失。
        scores.append(float(meta["bvb_score"][first]))  # 任务均分包含全部新轨迹。
        wins.append(float(meta["bvb_won"][first]))  # 满分成功率同样包含全部新轨迹。
        if mode >= 0:  # 延续缺失证据的处理，本轮不为它构造奖励。
            groups[meta["uid"][first]].append((uid, mode))  # 同题归组，不跨题、不跨步。
            modes.append(mode)  # 向量统计只用已知值。
    roles = []  # 每条有效轨迹只进入一次更新。
    zero_groups = 0  # 记录全组无父而策略优势为零的题数。
    for members in groups.values():  # 在每一道题内独立比较。
        patterns = {mode for _, mode in members}  # 相同向量之间不能形成严格支配。
        maxima = {m for m in patterns if not any(m != p and (m & p) == m for p in patterns)}  # 父向量保留所有已有的 1 且至少新增一个 1。
        positive = sum(m in maxima for _, m in members)  # 基线按 rollout 人数计算，重复模式也各自计数。
        mean_reward = positive / len(members)  # 组均值只减一次，不除以标准差。
        zero_groups += int(positive == len(members))  # 全组无父时自然得到零优势。
        roles.extend((uid, int(m in maxima) - mean_reward) for uid, m in members)  # 二值奖励传播到整条轨迹。
    advantages = dict(roles)  # 以采集端身份关联最终训练标签。
    labels = [dict(traj_uid=str(uid), group_uid=str(meta["uid"][idx[0]]), mode=int(meta["bvb_mode"][idx[0]]), advantage=advantages.get(uid)) for uid, idx in rows.items()]  # 未使用轨迹标记为空优势。
    save_rollouts("train_labels", step, labels)  # 标签与原始训练轨迹通过 traj_uid 对齐。
    output = defaultdict(list)  # 每个模型输入字段按动作行拼接。
    for uid, advantage in roles:  # 零优势样本也使用一次，不补采。
        data = {key: batch.batch[key][rows[uid]].cpu() for key in FIELDS}  # 复用更新前冻结的旧概率和原动作行。
        for key in FIELDS:  # PPO 分母沿用 GRPO 的 actor 重算概率。
            output[key].append(data[key])  # 行数可以不同。
        old = data["old_log_probs"]  # 形状为动作行数乘回答长度。
        length = data["attention_mask"][:, -old.size(1):].sum().item()  # 全 rollout 的有效动作 token 数。
        output["advantages"].append(torch.full_like(old, advantage))  # 所有轮继承同一带符号角色。
        output["bvb_weight"].append(old.new_full((old.size(0), 1), 1 / (length * len(roles))))  # 切微批后不改分母。
    metrics = dict(score=sum(scores)/len(rows), accuracy=sum(wins)/len(rows), uses=len(roles), groups=len(groups), missing=len(rows)-len(modes), zero_adv_groups=zero_groups)  # 回报、使用量及零信号组分别记录。
    response_width = batch.batch["responses"].shape[-1]  # 只取输出 token 对应的掩码。
    lengths = batch.batch["attention_mask"][:, -response_width:].sum(-1).tolist()  # 按真实动作行计数，忽略 padding。
    metrics["tokens_per_attempt"] = sum(sum(lengths[i] for i in ids) / len(ids) for ids in rows.values()) / len(rows)  # 先求每条购物的平均，再按购物等权。
    if groups:  # 当存在完整向量时记录实际组均人数。
        metrics["group_size"] = len(roles)/len(groups)  # 无缺失时固定为八。
    if modes:  # 向量齐全样本独立计数。
        metrics["all_bits"] = sum(v == 255 for v in modes)/len(rows)  # 新采完整任务的全部达标率。
        metrics["ones"] = sum(v.bit_count() for v in modes)/len(modes)  # 平均 1 的数目。
        for i in range(8):  # 位序与向量报告一致。
            metrics[f"bit{i+1}"] = sum((v >> (7-i)) & 1 for v in modes)/len(modes)  # 新采轨迹逐位通过率。
    return {k: torch.cat(v) for k, v in output.items()}, metrics  # 空计划返回空字典并正常推进 trainer 轮数。
