"""Build reproducible teacher pilot, development, and supplement task lists."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing, redirect_stdout
import json
from pathlib import Path
from random import Random
import re
import sys

from .data_paths import PROJECT_ROOT, RAW_TRAJECTORIES, TASKS_DIR


SHOP_ENV = PROJECT_ROOT / "environments" / "ShopSimulator" / "shop_env"
DEFAULT_LABELS = PROJECT_ROOT.parent / "shopping-grpo-longhorizon" / "data" / "sft_pure_v4" / "difficulty_labels.jsonl"
PRICE_HINT = re.compile(
    r"(?:预算|价格|售价|价钱|价位|总价|费用|成本|花费|多少钱|"
    r"[零一二三四五六七八九十百千万两\d]+(?:\.\d+)?\s*(?:元|块|钱)|"
    r"\d+(?:\.\d+)?\s*(?:左右|上下|出头))"
)


def _read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _strategy_label(label):
    if label.get("difficulty") == "hard":
        return True
    return label.get("difficulty") == "medium" and (
        label.get("needs_query_rewrite") or label.get("needs_candidate_comparison")
    )


def _audit_candidates(tasks, labels, target_asins=None):
    sys.path.insert(0, str(SHOP_ENV))
    from web_agent_site.engine.engine import load_products
    from web_agent_site.engine.goal import get_goals
    from web_agent_site.engine.reward import evaluate_purchase
    from web_agent_site.engine.variant_price import candidate_options_for_evaluation, resolve_variant_price

    with redirect_stdout(sys.stderr):
        products, by_asin, prices, _ = load_products(SHOP_ENV / "data" / "items_eval_train.json", human_goals=0)
        goals = get_goals(products, prices)

    candidates = {}
    for task in tasks:
        task_id = task["task_id"]
        goal = goals[task_id]
        if task["instruction"] != goal["instruction_text"]:
            raise ValueError(f"Task {task_id} no longer matches the local environment")
        if goal["unresolved_option_requirements"]:
            continue
        budget = goal["price_upper"]
        if budget is None and PRICE_HINT.search(task["instruction"]):
            continue
        product = by_asin[goal["asin"]]
        selected, selection = candidate_options_for_evaluation(product, goal["required_options_by_key"])
        if selection["status"] != "pass":
            continue
        price = resolve_variant_price(product, selected)
        if price["status"] != "pass":
            continue
        result = evaluate_purchase(product, goal, selected_options=selected, price_resolution=price)
        if result.reward_type != "gold_purchase" or not result.reward_valid:
            continue
        candidates[task_id] = {
            **task,
            "category": goal["category"].split("›")[0].strip(),
            "required_option_axes": len(goal["required_options_by_key"]),
            "has_brand_requirement": bool(goal["expected_brand"]),
            "has_model_requirement": bool(goal["expected_model"]),
            "has_budget": budget is not None,
            "near_budget": budget is not None and price["price"] >= 0.9 * budget,
            "price_resolution_method": price["method"],
        }
        if task_id in labels:
            candidates[task_id]["historical_difficulty"] = labels[task_id]["difficulty"]
        if target_asins is not None:
            target_asins[task_id] = goal["asin"]
    return candidates


def _cover_categories(ids, candidates, count, per_category, rng):
    by_category = defaultdict(list)
    for task_id in sorted(ids):
        by_category[candidates[task_id]["category"]].append(task_id)
    chosen = []
    for category in sorted(by_category):
        group = by_category[category]
        chosen.extend(rng.sample(group, min(per_category, len(group))))
    return chosen + rng.sample(sorted(ids - set(chosen)), count - len(chosen))


def _build_lists(candidates, labels, rng):
    # Task 0 was the pre-pilot smoke test and stays outside the sampling splits.
    available = set(candidates) - {0}
    dev = _cover_categories(available, candidates, 200, 1, rng)
    available.difference_update(dev)
    coverage = _cover_categories(available, candidates, 200, 2, rng)
    available.difference_update(coverage)
    pilot = [{**candidates[task_id], "sampling_group": "category_coverage"} for task_id in coverage]

    targeted = (
        ("strategy", 30, lambda r: _strategy_label(labels.get(r["task_id"], {}))),
        ("multiple_option_axes", 25, lambda r: r["required_option_axes"] >= 2),
        ("brand_requirement", 15, lambda r: r["has_brand_requirement"]),
        ("model_requirement", 10, lambda r: r["has_model_requirement"]),
        ("near_budget", 10, lambda r: r["near_budget"]),
        ("without_budget", 10, lambda r: not r["has_budget"]),
    )
    for group, count, matches in targeted:
        eligible = [task_id for task_id in sorted(available) if matches(candidates[task_id])]
        if len(eligible) < count:
            raise ValueError(f"Not enough eligible tasks for {group}: {len(eligible)} < {count}")
        selected = rng.sample(eligible, count)
        available.difference_update(selected)
        pilot.extend({**candidates[task_id], "sampling_group": group} for task_id in selected)
    rng.shuffle(pilot)
    return pilot, [candidates[task_id] for task_id in dev]


def _historical_behaviors(path, eligible_ids):
    behaviors = {}
    for row in _read_rows(path):
        task_id = row["task_id"]
        if task_id not in eligible_ids:
            continue
        opened = set()
        queries = set()
        for message in row["messages"]:
            if message["role"] != "assistant":
                continue
            for call in message.get("tool_calls", []):
                function = call["function"]
                args = json.loads(function["arguments"])
                if function["name"] == "open_product":
                    opened.add(args["asin"])
                elif function["name"] == "search_products":
                    queries.add(" ".join(args["query"].casefold().split()))
        behaviors[task_id] = (len(opened), len(queries))
    return behaviors


def _build_supplement(candidates, labels, target_asins, history_path, rng):
    from web_agent_site.engine.engine import PRODUCT_WINDOW, init_search_engine

    available = set(candidates)
    history = _historical_behaviors(history_path, available)

    def draw(group, count, matches):
        eligible = [task_id for task_id in sorted(available) if matches(task_id)]
        if len(eligible) < count:
            raise ValueError(f"Not enough eligible tasks for {group}: {len(eligible)} < {count}")
        selected = rng.sample(eligible, count)
        available.difference_update(selected)
        return selected

    compared = draw("historical candidate comparison", 45, lambda t: history.get(t, (0, 0))[0] >= 2)
    rewritten = draw(
        "historical query rewrite", 10,
        lambda t: history.get(t, (0, 0))[1] >= 2 and labels.get(t, {}).get("needs_query_rewrite"),
    )
    labeled = draw("candidate comparison label", 15, lambda t: labels.get(t, {}).get("needs_candidate_comparison"))
    varying = draw(
        "multiple options with varying prices", 100,
        lambda t: candidates[t]["required_option_axes"] >= 2
        and candidates[t]["price_resolution_method"] == "unique_effective_price_axis",
    )
    constant = draw(
        "multiple options with constant prices", 80,
        lambda t: candidates[t]["required_option_axes"] >= 2
        and candidates[t]["price_resolution_method"] == "constant_option_price",
    )

    ranks = {}
    order = sorted(available)
    rng.shuffle(order)
    with closing(init_search_engine(product_filepath=SHOP_ENV / "data" / "items_eval_train.json")) as search:
        for task_id in order:
            target = target_asins[task_id]
            for hit in search.search(candidates[task_id]["instruction"], k=3 * PRODUCT_WINDOW):
                if hit.asin == target and hit.rank > PRODUCT_WINDOW:
                    ranks[task_id] = hit.rank
                    break
            if len(ranks) == 70:
                break
    if len(ranks) != 70:
        raise ValueError(f"Found only {len(ranks)} verified second- or third-page search tasks")
    available.difference_update(ranks)
    coverage = _cover_categories(available, candidates, 80, 1, rng)

    first, rest = [], []
    for name, selected in (
        ("candidate_comparison", compared + labeled),
        ("query_rewrite", rewritten),
        ("multiple_options_varying_price", varying),
        ("multiple_options_constant_price", constant),
        ("deeper_retrieval", list(ranks)),
        ("category_coverage", coverage),
    ):
        rng.shuffle(selected)
        group = []
        for task_id in selected:
            row = {**candidates[task_id], "sampling_group": name}
            if name == "candidate_comparison":
                row["comparison_evidence"] = "historical_actions" if task_id in compared else "historical_label"
            if task_id in ranks:
                row["baseline_search_rank"] = ranks[task_id]
            group.append(row)
        prefix_size = 3 * len(group) // 10
        first.extend(group[:prefix_size])
        rest.extend(group[prefix_size:])
    rng.shuffle(first)
    rng.shuffle(rest)
    return first + rest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output-dir", type=Path, default=TASKS_DIR)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--supplement", action="store_true", help="prepare the 400-task post-pilot list")
    parser.add_argument("--previous-raw", type=Path, default=RAW_TRAJECTORIES, help="attempts to exclude from supplemented tasks")
    args = parser.parse_args()
    names = ("teacher_supplement_tasks.jsonl",) if args.supplement else (
        "teacher_pilot_tasks.jsonl", "teacher_dev_tasks.jsonl",
    )
    targets = [args.output_dir / name for name in names]
    if any(path.exists() for path in targets):
        parser.error("an output file already exists, use a separate --output-dir to regenerate")

    labels = {row["task_id"]: row for row in _read_rows(args.labels)}
    tasks = _read_rows(TASKS_DIR / "teacher_train_tasks.jsonl")
    final_ids = {row["task_id"] for row in _read_rows(TASKS_DIR / "final_200_tasks.jsonl")}
    pool_ids = {row["task_id"] for row in tasks}
    if len(pool_ids) != len(tasks) or pool_ids & final_ids:
        raise ValueError("The teacher pool has duplicate IDs or contains Final-200 tasks")
    rng = Random(args.seed)
    if args.supplement:
        excluded = final_ids | {0}
        for path in (TASKS_DIR / "teacher_pilot_tasks.jsonl", TASKS_DIR / "teacher_dev_tasks.jsonl", args.previous_raw):
            excluded.update(row["task_id"] for row in _read_rows(path))
        remaining = [task for task in tasks if task["task_id"] not in excluded]
        target_asins = {}
        candidates = _audit_candidates(remaining, labels, target_asins)
        supplement = _build_supplement(candidates, labels, target_asins, args.labels.with_name("all.jsonl"), rng)
        batches = (supplement,)
    else:
        candidates = _audit_candidates(tasks, labels)
        batches = _build_lists(candidates, labels, rng)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in zip(targets, batches):
        with path.open("x", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"eligible={len(candidates)} seed={args.seed}")
    for name, rows in zip(names, batches):
        print(f"{name}: {len(rows)} tasks")
        if any("sampling_group" in row for row in rows):
            print(dict(Counter(row["sampling_group"] for row in rows)))


if __name__ == "__main__":
    main()
