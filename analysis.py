"""JSON report builder for the CLIP robustness study. Plots live in visualization/."""

import pandas as pd


def generate_enhanced_summary_report(df_clean, df_robustness, summary_report,
                                     prompt_resilience):
    """
    Generate comprehensive analysis report with detailed resilience metrics.

    Args:
        df_clean (pd.DataFrame): clean evaluation results
        df_robustness (pd.DataFrame): robustness test results
        summary_report (dict): base summary report to enhance
        prompt_resilience (pd.Series): prompt resilience scores from
                                       analyze_prompt_robustness()

    Returns:
        dict: enhanced report with 'prompt_resilience_analysis' section
    """
    enhanced_report = summary_report.copy()

    # Prompt and corruption statistics describe CLIP zero-shot only; the linear
    # probe is a separate model and is reported in its own section.
    df_probe = pd.DataFrame()
    if not df_robustness.empty:
        df_probe      = df_robustness[df_robustness["prompt"] == "linear_probe"]
        df_robustness = df_robustness[df_robustness["prompt"] != "linear_probe"]

    if not df_robustness.empty and len(prompt_resilience) > 0:
        prompt_rankings = []
        for i, (prompt, avg_drop) in enumerate(prompt_resilience.items()):
            prompt_rankings.append({
                "rank": i + 1,
                "prompt": prompt,
                "average_robustness_drop": float(avg_drop),
                "resilience_score": float(1.0 - avg_drop),
                "resilience_category": (
                    "High"   if avg_drop < 0.10 else
                    "Medium" if avg_drop < 0.20 else
                    "Low"
                ),
            })

        corruption_resilience = {}
        for corruption in df_robustness["corruption"].unique():
            corruption_data = df_robustness[df_robustness["corruption"] == corruption]
            cp_perf = (corruption_data
                       .groupby("prompt")["robustness_drop_top1"]
                       .mean()
                       .sort_values())
            cp_acc = corruption_data.groupby("prompt")["corrupted_top1"].mean()
            corruption_resilience[corruption] = {
                "best_prompt":            cp_acc.idxmax(),
                "best_corrupted_top1":    float(cp_acc.max()),
                "smallest_drop_prompt":   cp_perf.index[0],
                "best_resilience_drop":   float(cp_perf.iloc[0]),
                "worst_resilience_drop":  float(cp_perf.iloc[-1]),
                "ranking": [
                    {"prompt": p, "robustness_drop": float(d)}
                    for p, d in cp_perf.items()
                ],
            }

        top_resilient_prompts = prompt_rankings[:min(5, len(prompt_rankings))]

        statistical_insights = {
            "total_prompts_tested":               len(prompt_resilience),
            "total_corruptions_tested":           len(df_robustness["corruption"].unique()),
            "average_clean_accuracy":             float(df_clean["top1"].mean()),
            "average_robustness_drop_all_prompts": float(df_robustness["robustness_drop_top1"].mean()),
            "std_robustness_drop":                float(df_robustness["robustness_drop_top1"].std()),
            "best_worst_gap":                     float(prompt_resilience.iloc[-1] - prompt_resilience.iloc[0]),
        }

        recommendations = []
        if prompt_rankings:
            # Recommend by accuracy on corrupted images. A small drop alone can simply
            # mean the prompt was already worse on clean images.
            acc = df_robustness.groupby("prompt")["corrupted_top1"].mean()
            recommendations.append({
                "type":           "best_overall",
                "recommendation": f"Use '{acc.idxmax()}' for general robustness",
                "rationale":      f"Highest mean accuracy on corrupted images: {acc.max():.3f}",
            })
            for corruption, data in corruption_resilience.items():
                recommendations.append({
                    "type":           "corruption_specific",
                    "corruption":     corruption,
                    "recommendation": f"For {corruption}, use '{data['best_prompt']}'",
                    "rationale":      f"Accuracy on corrupted images: {data['best_corrupted_top1']:.3f}",
                })

        enhanced_report["prompt_resilience_analysis"] = {
            "overview": {
                "smallest_drop_prompt":   top_resilient_prompts[0]["prompt"]           if top_resilient_prompts else "N/A",
                "best_resilience_score":  top_resilient_prompts[0]["resilience_score"] if top_resilient_prompts else 0,
                "largest_drop_prompt":    prompt_rankings[-1]["prompt"]                if prompt_rankings       else "N/A",
                "worst_resilience_score": prompt_rankings[-1]["resilience_score"]      if prompt_rankings       else 0,
            },
            "top_resilient_prompts":         top_resilient_prompts,
            "complete_prompt_ranking":        prompt_rankings,
            "corruption_specific_resilience": corruption_resilience,
            "statistical_summary":            statistical_insights,
            "recommendations":                recommendations,
        }

    if not df_probe.empty:
        enhanced_report["linear_probe_analysis"] = {
            "average_robustness_drop": float(df_probe["robustness_drop_top1"].mean()),
            "per_corruption_drop": {
                c: float(d) for c, d in
                df_probe.groupby("corruption")["robustness_drop_top1"].mean().sort_values().items()
            },
        }

    return enhanced_report
