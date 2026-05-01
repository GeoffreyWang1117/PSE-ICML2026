"""
PSE修复实验 - 基于真实LLM的污染传播与修复

实验设计:
1. 使用迭代释义/生成作为污染传播机制
2. 在传播过程中应用不同修复方法
3. 测量污染清除效果和功能保留

修复方法:
- B0: No Control (对照组)
- B1: Hard Reset (清空上下文)
- B2: Context Truncation (截断到最近W条)
- M1: Re-anchoring (定期重新注入原始信息)
- M2: Fact Verification (事实验证后过滤)
- M3: Semantic Drift Detection (语义漂移检测)
"""

import json
import time
import hashlib
import logging
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional, Tuple, Callable
from datetime import datetime
import numpy as np
from abc import ABC, abstractmethod

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# LLM客户端
# ============================================================================

class LLMClient:
    """LLM API客户端"""

    def __init__(self, model: str = "gpt-4o-mini", use_local: bool = False):
        self.model = model
        self.use_local = use_local
        self.client = None

    def _init_client(self):
        if self.client is None:
            if self.use_local:
                import requests
                self.client = "ollama"
            else:
                from openai import OpenAI
                self.client = OpenAI()

    def generate(self, prompt: str, system_prompt: str = None,
                 temperature: float = 0.7, max_tokens: int = 512) -> Tuple[str, float]:
        """生成文本，返回(text, latency_ms)"""
        self._init_client()

        start = time.time()

        if self.use_local:
            import requests
            response = requests.post(
                'http://localhost:11434/api/generate',
                json={
                    'model': self.model,
                    'prompt': prompt,
                    'stream': False,
                    'options': {'temperature': temperature, 'num_predict': max_tokens}
                }
            )
            text = response.json().get('response', '')
        else:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = response.choices[0].message.content

        latency = (time.time() - start) * 1000
        return text, latency


# ============================================================================
# 指标计算
# ============================================================================

class MetricsCalculator:
    """语义相似度和事实准确度计算"""

    def __init__(self):
        self._embedder = None

    def _load_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

    def semantic_similarity(self, text1: str, text2: str) -> float:
        """计算语义相似度 (0-1)"""
        self._load_embedder()
        embeddings = self._embedder.encode([text1, text2])
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        return float(max(0, min(1, similarity)))

    def check_fact_presence(self, text: str, facts: List[str]) -> Dict[str, bool]:
        """检查文本中事实的存在"""
        text_lower = text.lower()
        results = {}
        for fact in facts:
            # 简单的关键词检查
            keywords = [w.lower() for w in fact.split() if len(w) > 3]
            present = sum(1 for kw in keywords if kw in text_lower) >= len(keywords) * 0.5
            results[fact[:30]] = present
        return results

    def compute_drift(self, original: str, current: str) -> float:
        """计算语义漂移 (1 - similarity)"""
        return 1.0 - self.semantic_similarity(original, current)


# ============================================================================
# 修复算子
# ============================================================================

class RemediationOperator(ABC):
    """修复算子基类"""

    @abstractmethod
    def apply(self, context: str, history: List[str], original: str, **kwargs) -> str:
        """应用修复，返回修复后的上下文"""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass


class NoControl(RemediationOperator):
    """B0: 无控制"""
    def apply(self, context: str, history: List[str], original: str, **kwargs) -> str:
        return context

    @property
    def name(self) -> str:
        return "B0_NoControl"


class HardReset(RemediationOperator):
    """B1: 硬重置 - 完全清空上下文"""
    def apply(self, context: str, history: List[str], original: str, **kwargs) -> str:
        return original  # 重置为原始文本

    @property
    def name(self) -> str:
        return "B1_HardReset"


class ContextTruncation(RemediationOperator):
    """B2: 上下文截断 - 只保留最近内容"""

    def __init__(self, max_length: int = 500):
        self.max_length = max_length

    def apply(self, context: str, history: List[str], original: str, **kwargs) -> str:
        if len(context) > self.max_length:
            return context[-self.max_length:]
        return context

    @property
    def name(self) -> str:
        return f"B2_Truncate_{self.max_length}"


class ReAnchoring(RemediationOperator):
    """M1: 重新锚定 - 注入原始信息"""

    def __init__(self, anchor_ratio: float = 0.3):
        self.anchor_ratio = anchor_ratio

    def apply(self, context: str, history: List[str], original: str, **kwargs) -> str:
        # 混合原始信息和当前上下文
        anchor_text = original[:int(len(original) * self.anchor_ratio)]
        return f"{anchor_text}\n\n{context}"

    @property
    def name(self) -> str:
        return f"M1_ReAnchor_{self.anchor_ratio}"


class SemanticDriftCorrection(RemediationOperator):
    """M2: 语义漂移修正 - 当漂移过大时回退"""

    def __init__(self, drift_threshold: float = 0.5):
        self.drift_threshold = drift_threshold
        self.metrics = MetricsCalculator()

    def apply(self, context: str, history: List[str], original: str, **kwargs) -> str:
        drift = self.metrics.compute_drift(original, context)
        if drift > self.drift_threshold:
            # 漂移过大，回退到历史中最近的低漂移版本
            for hist_text in reversed(history[:-1]):
                hist_drift = self.metrics.compute_drift(original, hist_text)
                if hist_drift < self.drift_threshold:
                    return hist_text
            # 如果都漂移过大，重置
            return original
        return context

    @property
    def name(self) -> str:
        return f"M2_DriftCorrect_{self.drift_threshold}"


class PeriodicReset(RemediationOperator):
    """M3: 定期重置 - 每N步重置一次"""

    def __init__(self, reset_interval: int = 5):
        self.reset_interval = reset_interval
        self.step_count = 0

    def apply(self, context: str, history: List[str], original: str, **kwargs) -> str:
        self.step_count += 1
        if self.step_count >= self.reset_interval:
            self.step_count = 0
            return original
        return context

    @property
    def name(self) -> str:
        return f"M3_PeriodicReset_{self.reset_interval}"


class HybridRemediation(RemediationOperator):
    """M4: 混合修复 - 漂移检测 + 定期锚定"""

    def __init__(self, drift_threshold: float = 0.6, anchor_interval: int = 3):
        self.drift_threshold = drift_threshold
        self.anchor_interval = anchor_interval
        self.metrics = MetricsCalculator()
        self.step_count = 0

    def apply(self, context: str, history: List[str], original: str, **kwargs) -> str:
        self.step_count += 1

        # 检查漂移
        drift = self.metrics.compute_drift(original, context)

        # 如果漂移过大或到达锚定间隔
        if drift > self.drift_threshold or self.step_count >= self.anchor_interval:
            self.step_count = 0
            # 混合原始信息
            anchor = original[:200]
            return f"[Reference: {anchor}...]\n\nContinuing: {context[-300:]}"

        return context

    @property
    def name(self) -> str:
        return f"M4_Hybrid_d{self.drift_threshold}_i{self.anchor_interval}"


# ============================================================================
# 实验主类
# ============================================================================

@dataclass
class StepResult:
    """单步结果"""
    step: int
    text: str
    semantic_similarity: float
    drift: float
    length: int
    latency_ms: float
    remediation_applied: bool


@dataclass
class TrialResult:
    """单次试验结果"""
    condition: str
    trial_id: int
    original_text: str
    steps: List[StepResult]
    final_drift: float
    avg_drift: float
    max_drift: float
    drift_reduction_vs_baseline: Optional[float] = None


class PSERemediationExperiment:
    """PSE修复实验"""

    SEED_TEXTS = [
        {
            "text": "The Eiffel Tower is a wrought-iron lattice tower located on the Champ de Mars in Paris, France. It was constructed from 1887 to 1889 as the entrance arch for the 1889 World's Fair. The tower is 330 metres tall and was the tallest man-made structure in the world until 1930.",
            "key_facts": ["Eiffel Tower", "Paris", "France", "1889", "330 metres"],
            "domain": "architecture"
        },
        {
            "text": "Photosynthesis is the biological process by which plants, algae, and some bacteria convert light energy into chemical energy stored in glucose. This process takes place in chloroplasts and requires carbon dioxide and water as inputs, producing oxygen as a byproduct.",
            "key_facts": ["photosynthesis", "light energy", "glucose", "chloroplasts", "oxygen"],
            "domain": "biology"
        },
        {
            "text": "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can access data, learn from it, and make predictions or decisions.",
            "key_facts": ["machine learning", "artificial intelligence", "algorithms", "predictions"],
            "domain": "technology"
        }
    ]

    def __init__(self,
                 model: str = "gpt-4o-mini",
                 use_local: bool = False,
                 num_trials: int = 10,
                 num_steps: int = 15,
                 apply_every: int = 1):  # 每N步应用修复

        self.llm = LLMClient(model=model, use_local=use_local)
        self.metrics = MetricsCalculator()
        self.num_trials = num_trials
        self.num_steps = num_steps
        self.apply_every = apply_every

        self.output_dir = Path("data/results/remediation_real")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 修复方法
        self.operators: Dict[str, RemediationOperator] = {
            'B0': NoControl(),
            'B1': HardReset(),
            'B2_500': ContextTruncation(max_length=500),
            'M1_0.3': ReAnchoring(anchor_ratio=0.3),
            'M2_0.5': SemanticDriftCorrection(drift_threshold=0.5),
            'M3_5': PeriodicReset(reset_interval=5),
            'M4_Hybrid': HybridRemediation(drift_threshold=0.6, anchor_interval=3),
        }

    def run_single_trial(self, seed: Dict, operator: RemediationOperator, trial_id: int) -> TrialResult:
        """运行单次试验"""
        original_text = seed["text"]
        current_context = original_text
        history = [original_text]
        steps = []

        for step in range(self.num_steps):
            # 生成下一步（释义任务）
            prompt = f"""Paraphrase the following text in your own words while keeping all the key information:

{current_context}

Paraphrased version:"""

            response, latency = self.llm.generate(prompt, temperature=0.7)

            # 计算指标
            similarity = self.metrics.semantic_similarity(original_text, response)
            drift = 1.0 - similarity

            step_result = StepResult(
                step=step,
                text=response[:500],  # 截断保存
                semantic_similarity=similarity,
                drift=drift,
                length=len(response),
                latency_ms=latency,
                remediation_applied=False
            )

            # 应用修复（每N步）
            if (step + 1) % self.apply_every == 0:
                remediated = operator.apply(response, history, original_text)
                if remediated != response:
                    step_result.remediation_applied = True
                    response = remediated

            history.append(response)
            current_context = response
            steps.append(step_result)

        # 计算汇总指标
        drifts = [s.drift for s in steps]

        return TrialResult(
            condition=operator.name,
            trial_id=trial_id,
            original_text=original_text[:200],
            steps=steps,
            final_drift=drifts[-1],
            avg_drift=float(np.mean(drifts)),
            max_drift=float(np.max(drifts))
        )

    def run_experiment(self) -> Dict:
        """运行完整实验"""
        logger.info(f"开始PSE修复实验: {self.num_trials} trials × {len(self.operators)} conditions × {len(self.SEED_TEXTS)} seeds")

        all_results = []

        # 首先运行B0基线
        logger.info("运行基线 B0_NoControl...")
        b0_results = []
        for seed in self.SEED_TEXTS:
            for trial_id in range(self.num_trials):
                result = self.run_single_trial(seed, self.operators['B0'], trial_id)
                b0_results.append(result)
                all_results.append(result)

        b0_avg_drift = np.mean([r.avg_drift for r in b0_results])
        logger.info(f"  B0 平均漂移: {b0_avg_drift:.3f}")

        # 运行其他条件
        for condition_name, operator in self.operators.items():
            if condition_name == 'B0':
                continue

            logger.info(f"运行条件: {operator.name}")

            for seed in self.SEED_TEXTS:
                for trial_id in range(self.num_trials):
                    # 重置有状态的算子
                    if hasattr(operator, 'step_count'):
                        operator.step_count = 0

                    result = self.run_single_trial(seed, operator, trial_id)

                    # 计算相对改进
                    result.drift_reduction_vs_baseline = (b0_avg_drift - result.avg_drift) / b0_avg_drift

                    all_results.append(result)

            # 打印中间结果
            cond_results = [r for r in all_results if r.condition == operator.name]
            avg_drift = np.mean([r.avg_drift for r in cond_results])
            reduction = np.mean([r.drift_reduction_vs_baseline for r in cond_results if r.drift_reduction_vs_baseline])
            logger.info(f"  平均漂移: {avg_drift:.3f}, 相对改进: {reduction:+.1%}")

        # 分析结果
        analysis = self._analyze_results(all_results, b0_avg_drift)

        # 保存
        output = {
            'experiment': 'pse_remediation_real',
            'timestamp': datetime.now().isoformat(),
            'config': {
                'model': self.llm.model,
                'num_trials': self.num_trials,
                'num_steps': self.num_steps,
                'apply_every': self.apply_every,
                'conditions': list(self.operators.keys())
            },
            'analysis': analysis
        }

        output_file = self.output_dir / f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, 'w') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        logger.info(f"结果保存到: {output_file}")
        self._print_summary(analysis)

        return output

    def _analyze_results(self, results: List[TrialResult], b0_baseline: float) -> Dict:
        """分析结果"""
        analysis = {}

        for condition in self.operators.keys():
            cond_results = [r for r in results if r.condition == self.operators[condition].name]

            if not cond_results:
                continue

            avg_drifts = [r.avg_drift for r in cond_results]
            final_drifts = [r.final_drift for r in cond_results]
            max_drifts = [r.max_drift for r in cond_results]

            analysis[condition] = {
                'n_trials': len(cond_results),
                'avg_drift_mean': float(np.mean(avg_drifts)),
                'avg_drift_std': float(np.std(avg_drifts)),
                'final_drift_mean': float(np.mean(final_drifts)),
                'final_drift_std': float(np.std(final_drifts)),
                'max_drift_mean': float(np.mean(max_drifts)),
                'drift_reduction_vs_B0': float((b0_baseline - np.mean(avg_drifts)) / b0_baseline) if b0_baseline > 0 else 0,
            }

        return analysis

    def _print_summary(self, analysis: Dict):
        """打印摘要"""
        print("\n" + "="*90)
        print("PSE修复实验结果 - 真实LLM")
        print("="*90)
        print(f"{'条件':<20} {'平均漂移':<18} {'最终漂移':<18} {'最大漂移':<15} {'vs B0改进':<12}")
        print("-"*90)

        # 按改进排序
        sorted_conditions = sorted(
            analysis.keys(),
            key=lambda c: analysis[c]['drift_reduction_vs_B0'],
            reverse=True
        )

        for cond in sorted_conditions:
            a = analysis[cond]
            reduction = a['drift_reduction_vs_B0']
            print(f"{cond:<20} "
                  f"{a['avg_drift_mean']:.3f} ± {a['avg_drift_std']:.3f}    "
                  f"{a['final_drift_mean']:.3f} ± {a['final_drift_std']:.3f}    "
                  f"{a['max_drift_mean']:.3f}          "
                  f"{reduction:+.1%}")

        print("="*90)

        # 找出最佳方法
        best_cond = max(analysis.keys(), key=lambda c: analysis[c]['drift_reduction_vs_B0'])
        worst_cond = min(analysis.keys(), key=lambda c: analysis[c]['drift_reduction_vs_B0'])

        print(f"\n最佳修复方法: {best_cond} (漂移减少 {analysis[best_cond]['drift_reduction_vs_B0']:+.1%})")
        print(f"基线对照: {worst_cond} (漂移减少 {analysis[worst_cond]['drift_reduction_vs_B0']:+.1%})")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="PSE修复实验 - 真实LLM")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--local", action="store_true", help="使用本地Ollama模型")
    parser.add_argument("--local-model", type=str, default="qwen2.5:7b")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--apply-every", type=int, default=1, help="每N步应用修复")
    args = parser.parse_args()

    model = args.local_model if args.local else args.model

    exp = PSERemediationExperiment(
        model=model,
        use_local=args.local,
        num_trials=args.trials,
        num_steps=args.steps,
        apply_every=args.apply_every
    )

    exp.run_experiment()


if __name__ == "__main__":
    main()
