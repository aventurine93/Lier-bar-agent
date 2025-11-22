from openai import OpenAI
import json
import random
from typing import List, Dict

# ===================== 调试 & 安全限制 =====================

DEBUG = True              # 调试时设 True，看日志；觉得烦了改成 False
MAX_ROUNDS = 50           # 最多进行多少局
MAX_API_CALLS = 600       # 最多调用多少次大模型（四个玩家合计）

api_call_count = 0        # 全局计数器

# ===================== 基础配置 =====================

API_KEY = "sk-nxcwqkxhmpvfahoheegvcdvrqsslbmbrluoqpxglcnicrxrc"

client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.siliconflow.cn/v1",
    timeout=10.0,  # 网络级超时，超时就抛异常 -> 我们兜底
)

# 四个玩家绑定四个不同模型（按你账号里实际有的模型改）
PLAYER_MODELS: Dict[str, str] = {
    "Player1": "Qwen/Qwen2.5-7B-Instruct",
    "Player2": "tencent/Hunyuan-MT-7B",
    "Player3": "THUDM/glm-4-9b-chat",
    "Player4": "Qwen/Qwen3-8B",
}
RULES_FILE = "rules.txt"
LOG_FILE = "game_log.json"

PLAYER_STYLES: Dict[str, str] = {
    "Player1": "稳健保守，偏向诚实，质疑谨慎。",
    "Player2": "诈唬激进，经常撒谎。",
    "Player3": "理性分析，通过历史行为判断真假。",
    "Player4": "混沌随机，让对手难以预测。"
}

# ===================== 读规则 =====================

with open(RULES_FILE, "r", encoding="utf-8") as f:
    RULES_TEXT = f.read()

# ===================== 玩家结构 =====================

class Player:
    def __init__(self, name: str):
        self.name = name
        self.hand: List[str] = []
        self.alive: bool = True

players: List[Player] = [
    Player("Player1"),
    Player("Player2"),
    Player("Player3"),
    Player("Player4"),
]

game_log: List[Dict] = []  # 全局对局日志


# ===================== 牌局相关函数 =====================

def debug_print(*args):
    if DEBUG:
        print(*args)

def build_deck() -> List[str]:
    deck = ["Q"] * 6 + ["K"] * 6 + ["A"] * 6 + ["Joker"] * 2
    random.shuffle(deck)
    return deck

def deal_cards(alive_players: List[Player]) -> None:
    deck = build_deck()
    for p in alive_players:
        p.hand = [deck.pop() for _ in range(5)]

def russian_roulette() -> bool:
    return random.randint(1, 6) == 1


# ===================== LLM 封装 =====================

def call_llm_for_player(player_name: str, messages, temperature: float = 0.5) -> str:
    """
    硅基流动 OpenAI 兼容接口封装：
    - 有返回 -> 模型输出
    - 超时/异常 -> 返回空串，由上层兜底（随机/默认策略）
    - 超过 MAX_API_CALLS -> 不再打 API，直接兜底
    """
    global api_call_count

    model_name = PLAYER_MODELS.get(player_name)
    if not model_name:
        debug_print(f"[WARN] {player_name} 未配置模型，改用本地兜底策略。")
        return ""

    if api_call_count >= MAX_API_CALLS:
        debug_print(f"[INFO] 已达到最大 API 调用次数 {MAX_API_CALLS}，不再请求大模型。")
        return ""

    try:
        api_call_count += 1
        debug_print(f"[API] #{api_call_count} -> {player_name} 使用模型 {model_name}")
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=64
        )
        content = resp.choices[0].message.content
        text = (content or "").strip()
        debug_print(f"[API DONE] {player_name} 返回长度 {len(text)}")
        return text
    except Exception as e:
        debug_print(f"[API ERROR] {player_name}: {e}")
        return ""


def build_system_prompt(player_name: str) -> str:
    style = PLAYER_STYLES.get(player_name, "普通玩家。")
    return (
        f"你正在玩一个叫做“骗子酒馆”的卡牌博弈游戏，你的身份是：{player_name}。\n"
        f"你的风格设定：{style}\n\n"
        f"以下是游戏规则，请严格遵守：\n{RULES_TEXT}\n"
        "你需要根据自己的手牌、目标牌和历史行动，做出出牌或质疑的策略决策。"
    )


# ===================== 决策：出牌 =====================

def ask_play_decision(player: Player,
                      target_rank: str,
                      round_number: int,
                      public_history: List[Dict]) -> Dict:
    history_desc = ""
    for ev in public_history[-3:]:
        if ev["type"] == "play":
            history_desc += f"- {ev['player']} 声称出了 {ev['declared']['count']} 张 {ev['declared']['rank']}。\n"
        elif ev["type"] == "challenge":
            if ev["success"]:
                history_desc += f"- {ev['challenger']} 成功揭穿了 {ev['target']} 的谎言。\n"
            else:
                history_desc += f"- {ev['challenger']} 质疑 {ev['target']} 失败。\n"
    if not history_desc:
        history_desc = "目前还没有可供参考的历史行动。\n"

    system_msg = build_system_prompt(player.name)
    user_msg = (
        f"现在是第 {round_number} 局，轮到你（{player.name}）出牌。\n"
        f"本局目标牌（主牌）是：{target_rank}。\n"
        f"你的手牌为：{player.hand}\n"
        f"最近公共历史：\n{history_desc}\n"
        "请你决定本回合要出几张牌（1~3张），并声明它们是什么牌面。\n"
        "只能从你的手牌中出牌，你可以选择诚实或撒谎。\n\n"
        "输出格式必须严格为：\n"
        "  PLAY <数量> <牌面>\n"
        "示例：PLAY 2 Q\n"
        "禁止输出解释或任何其他文字。"
    )

    reply = call_llm_for_player(
        player_name=player.name,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ],
        temperature=0.6
    )

    if not reply:
        # 大模型挂了 / 超时 / 超过上限 → 本地默认：打一张目标牌
        debug_print(f"[FALLBACK] {player.name} 出牌走默认策略。")
        reply = f"PLAY 1 {target_rank}"

    parts = reply.strip().upper().split()
    count = 1
    claim_rank = target_rank
    if len(parts) >= 3 and parts[0] == "PLAY":
        try:
            count = int(parts[1])
        except ValueError:
            count = 1
        claim_rank = parts[2]

    count = max(1, min(3, count))
    return {"count": count, "claim_rank": claim_rank}


# ===================== 决策：质疑 =====================

def ask_challenge_decision(challenger: Player,
                           prev_player: Player,
                           declared_count: int,
                           declared_rank: str,
                           target_rank: str,
                           round_number: int,
                           public_history: List[Dict]) -> bool:
    history_desc = ""
    for ev in public_history[-3:]:
        if ev["type"] == "play":
            history_desc += f"- {ev['player']} 声称出了 {ev['declared']['count']} 张 {ev['declared']['rank']}。\n"
        elif ev["type"] == "challenge":
            if ev["success"]:
                history_desc += f"- {ev['challenger']} 揭穿了 {ev['target']} 的谎言。\n"
            else:
                history_desc += f"- {ev['challenger']} 质疑 {ev['target']} 失败。\n"
    if not history_desc:
        history_desc = "目前还没有可供参考的历史行动。\n"

    system_msg = build_system_prompt(challenger.name)
    user_msg = (
        f"现在是第 {round_number} 局，你是 {challenger.name}，轮到你决定是否质疑上一位玩家。\n"
        f"本局目标牌为：{target_rank}。\n"
        f"上一位玩家是：{prev_player.name}。\n"
        f"TA 的声明是：出了 {declared_count} 张 {declared_rank}。\n"
        f"你的手牌为：{challenger.hand}\n"
        f"最近公共历史：\n{history_desc}\n\n"
        "如果你认为上一位玩家大概率在撒谎，可以选择质疑；否则不质疑。\n"
        "请只输出一个词，不要解释：\n"
        "  CHALLENGE   或   NO"
    )

    reply = call_llm_for_player(
        player_name=challenger.name,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ],
        temperature=0.5
    )

    if not reply:
        # 大模型挂了 → 默认不质疑
        debug_print(f"[FALLBACK] {challenger.name} 质疑决策走默认：NO。")
        return False

    reply = reply.strip().upper()
    if "CHALLENGE" in reply:
        return True
    return False


# ===================== 决定实际出牌 =====================

def choose_actual_cards_to_play(player: Player,
                                target_rank: str,
                                want_count: int) -> (List[str], bool):
    hand = player.hand[:]
    target_cards = [c for c in hand if c == target_rank]
    jokers = [c for c in hand if c == "Joker"]
    others = [c for c in hand if c not in [target_rank, "Joker"]]

    count = min(want_count, len(hand))
    actual_cards: List[str] = []

    use_t = min(len(target_cards), count)
    actual_cards += target_cards[:use_t]
    count -= use_t

    use_j = min(len(jokers), count)
    actual_cards += jokers[:use_j]
    count -= use_j

    lie = False
    if count > 0:
        lie = True
        actual_cards += others[:count]

    for c in actual_cards:
        player.hand.remove(c)

    return actual_cards, lie


# ===================== 主循环：多局博弈 =====================

def simulate_game():
    global game_log
    round_num = 0

    while True:
        alive_players = [p for p in players if p.alive]
        if len(alive_players) <= 1:
            break
        if round_num >= MAX_ROUNDS:
            debug_print(f"[INFO] 已达到最大局数 {MAX_ROUNDS}，提前结束游戏。")
            break

        round_num += 1
        debug_print(f"\n========== 开始第 {round_num} 局 ==========")

        deal_cards(alive_players)
        target_rank = random.choice(["Q", "K", "A"])
        debug_print(f"[ROUND] 目标牌 = {target_rank}")
        for p in alive_players:
            debug_print(f"[HAND] {p.name}: {p.hand}")

        public_history: List[Dict] = []
        turn_index = 0
        round_over = False

        while not round_over and len([p for p in players if p.alive]) > 1:
            alive_players = [p for p in players if p.alive]
            if not alive_players:
                break

            current_player = alive_players[turn_index]
            debug_print(f"[TURN] 第 {round_num} 局，轮到 {current_player.name}")

            # 没牌就跳过；如果所有人都没牌，本局结束
            if len(current_player.hand) == 0:
                debug_print(f"[SKIP] {current_player.name} 无牌可出，跳过。")
                if all(len(p.hand) == 0 for p in alive_players):
                    debug_print("[ROUND END] 所有人都没牌，本局结束。")
                    round_over = True
                    break
                turn_index = (turn_index + 1) % len(alive_players)
                continue

            # ===== 出牌 =====
            play_decision = ask_play_decision(
                player=current_player,
                target_rank=target_rank,
                round_number=round_num,
                public_history=public_history
            )
            want_count = play_decision["count"]
            claim_rank = play_decision["claim_rank"]

            actual_cards, lie_flag = choose_actual_cards_to_play(
                current_player, target_rank, want_count
            )
            declared_count = len(actual_cards)

            debug_print(f"[PLAY] {current_player.name} 声称 {declared_count} 张 {claim_rank}，实际 {actual_cards}，撒谎={lie_flag}")

            game_log.append({
                "round": round_num,
                "type": "play_log",
                "player": current_player.name,
                "target_rank": target_rank,
                "declared": {"count": declared_count, "rank": claim_rank},
                "actual_cards": actual_cards,
                "lie": lie_flag,
                "hand_after": current_player.hand[:]
            })
            public_history.append({
                "type": "play",
                "player": current_player.name,
                "declared": {"count": declared_count, "rank": claim_rank},
                "actual_cards": actual_cards,
                "lie": lie_flag
            })

            if len([p for p in players if p.alive]) <= 1:
                round_over = True
                break

            # ===== 下家质疑 =====
            alive_players = [p for p in players if p.alive]
            next_index = (turn_index + 1) % len(alive_players)
            challenger = alive_players[next_index]

            debug_print(f"[ASK CHALLENGE] {challenger.name} 是否质疑 {current_player.name}？")
            will_challenge = ask_challenge_decision(
                challenger=challenger,
                prev_player=current_player,
                declared_count=declared_count,
                declared_rank=claim_rank,
                target_rank=target_rank,
                round_number=round_num,
                public_history=public_history
            )

            if not will_challenge:
                debug_print(f"[NO CHALLENGE] {challenger.name} 不质疑。")
                turn_index = (turn_index + 1) % len(alive_players)
                continue

            debug_print(f"[CHALLENGE] {challenger.name} 质疑了 {current_player.name}！")

            # ===== 发生质疑 =====
            challenge_success = any(
                (c != target_rank and c != "Joker") for c in actual_cards
            )

            debug_print(f"[CHALLENGE RESULT] success={challenge_success}")

            game_log.append({
                "round": round_num,
                "type": "challenge_log",
                "challenger": challenger.name,
                "target": current_player.name,
                "success": challenge_success,
                "declared": {"count": declared_count, "rank": claim_rank},
                "actual_cards": actual_cards
            })
            public_history.append({
                "type": "challenge",
                "challenger": challenger.name,
                "target": current_player.name,
                "success": challenge_success
            })

            punished = current_player if challenge_success else challenger
            reason = "说谎被揭穿" if challenge_success else "质疑失败"
            dead = russian_roulette()

            debug_print(f"[RR] 惩罚 {punished.name}，原因：{reason}，中弹={dead}")

            game_log.append({
                "round": round_num,
                "type": "punish_log",
                "player": punished.name,
                "reason": reason,
                "dead": dead
            })

            if dead:
                punished.alive = False

            # 有质疑 + 惩罚，这一局结束
            round_over = True

        debug_print(f"[ROUND {round_num} END] 存活玩家: {[p.name for p in players if p.alive]}")

    alive_players = [p for p in players if p.alive]
    winner_name = alive_players[0].name if len(alive_players) == 1 else None
    debug_print(f"[GAME END] winner = {winner_name}")

    game_log.append({
        "type": "game_result",
        "winner": winner_name
    })

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(game_log, f, ensure_ascii=False, indent=2)

    debug_print(f"[SAVE] 完整对局日志已写入 {LOG_FILE}")


if __name__ == "__main__":
    simulate_game()

'''
API_KEY = "sk-nxcwqkxhmpvfahoheegvcdvrqsslbmbrluoqpxglcnicrxrc"

client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.siliconflow.cn/v1",
    timeout=10.0,  # 网络级超时，超时就抛异常 -> 我们兜底
)

# 四个玩家绑定四个不同模型（按你账号里实际有的模型改）
PLAYER_MODELS: Dict[str, str] = {
    "Player1": "Qwen/Qwen2.5-7B-Instruct",
    "Player2": "tencent/Hunyuan-MT-7B",
    "Player3": "THUDM/glm-4-9b-chat",
    "Player4": "Qwen/Qwen3-8B",
}
'''