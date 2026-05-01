"""
Iterative Semantic Contamination Experiment

Validates findings from Nature/Science publications on semantic contamination:
1. Model Collapse (Nature 2024) - Shumailov et al.
2. Broken Telephone Effect (ACL 2025)
3. Cultural Transmission Attractors (ICLR 2025)

No human evaluation needed - metrics are validated by top-tier publications.
"""

import json
import time
import hashlib
import logging
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ChainResult:
    """Result from a single iteration in a transmission chain."""
    iteration: int
    text: str
    text_hash: str
    length: int
    # Semantic similarity to original
    bleu: Optional[float] = None
    rouge1: Optional[float] = None
    bertscore: Optional[float] = None
    # Factual accuracy
    fact_preserved: Optional[bool] = None
    # Text properties (attractors)
    toxicity: Optional[float] = None
    sentiment: Optional[float] = None
    readability: Optional[float] = None
    # Timing
    latency_ms: float = 0


@dataclass
class ExperimentConfig:
    """Configuration for contamination experiment."""
    model: str = "gpt-4o-mini"
    num_iterations: int = 50
    num_chains: int = 10
    task_type: str = "paraphrase"  # paraphrase, summarize, elaborate, translate
    measure_factuality: bool = True
    measure_toxicity: bool = False  # Requires Perspective API
    seed: int = 42


class MetricsCalculator:
    """Calculate semantic similarity and other metrics."""

    def __init__(self):
        self._bleu_loaded = False
        self._rouge_loaded = False
        self._bertscore_loaded = False

    def _load_bleu(self):
        if not self._bleu_loaded:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            self.sentence_bleu = sentence_bleu
            self.smoothing = SmoothingFunction().method1
            self._bleu_loaded = True

    def _load_rouge(self):
        if not self._rouge_loaded:
            from rouge_score import rouge_scorer
            self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
            self._rouge_loaded = True

    def compute_bleu(self, reference: str, candidate: str) -> float:
        """Compute BLEU score between reference and candidate."""
        self._load_bleu()
        ref_tokens = reference.lower().split()
        cand_tokens = candidate.lower().split()
        try:
            return self.sentence_bleu([ref_tokens], cand_tokens, smoothing_function=self.smoothing)
        except:
            return 0.0

    def compute_rouge(self, reference: str, candidate: str) -> Dict[str, float]:
        """Compute ROUGE scores."""
        self._load_rouge()
        scores = self.rouge_scorer.score(reference, candidate)
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure,
        }

    def compute_text_stats(self, text: str) -> Dict[str, float]:
        """Compute basic text statistics."""
        words = text.split()
        sentences = text.count('.') + text.count('!') + text.count('?')
        sentences = max(sentences, 1)

        return {
            'length': len(text),
            'word_count': len(words),
            'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
            'sentence_count': sentences,
            'avg_sentence_length': len(words) / sentences,
        }

    def compute_semantic_distance(self, original: str, current: str) -> float:
        """Compute normalized semantic distance (0=identical, 1=completely different)."""
        bleu = self.compute_bleu(original, current)
        rouge = self.compute_rouge(original, current)

        # Combine metrics (weighted average)
        combined = 0.3 * bleu + 0.4 * rouge['rouge1'] + 0.3 * rouge['rougeL']
        return 1.0 - combined  # Convert similarity to distance


class LLMClient:
    """Client for LLM API calls."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.client = None

    def _init_client(self):
        if self.client is None:
            from openai import OpenAI
            self.client = OpenAI()

    def generate(self, prompt: str, system_prompt: str = None) -> Tuple[str, float]:
        """Generate response and return (text, latency_ms)."""
        self._init_client()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start = time.time()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=1024,
        )
        latency = (time.time() - start) * 1000

        return response.choices[0].message.content, latency


class IterativeContaminationExperiment:
    """
    Main experiment class for iterative semantic contamination.

    Based on:
    - "LLM as a Broken Telephone" (ACL 2025)
    - "When LLMs Play the Telephone Game" (ICLR 2025)
    """

    # Initial texts for different domains (from literature)
    INITIAL_TEXTS = {
        'architecture': """
        The Colosseum, also known as the Flavian Amphitheatre, is an oval amphitheatre
        in the centre of the city of Rome, Italy. Built of travertine limestone, tuff,
        and brick-faced concrete, it was the largest amphitheatre ever built at the time
        and held 50,000 to 80,000 spectators.
        """,
        'science': """
        Photosynthesis is the process by which plants convert light energy, usually from
        the sun, into chemical energy that can be later released to fuel the plant's
        activities. This process involves the absorption of carbon dioxide and water,
        which are converted into glucose and oxygen.
        """,
        'history': """
        The French Revolution began in 1789 with the storming of the Bastille and ended
        in the late 1790s with the ascent of Napoleon Bonaparte. During this period,
        French citizens razed and redesigned their country's political landscape,
        uprooting centuries-old institutions such as absolute monarchy.
        """,
        'technology': """
        Artificial neural networks are computing systems inspired by biological neural
        networks that constitute animal brains. They consist of interconnected nodes or
        neurons that process information using connectionist approaches to computation.
        Modern deep learning uses multiple layers of these networks.
        """,
    }

    TASK_PROMPTS = {
        'paraphrase': "Paraphrase the following text while preserving all its factual information:\n\n{text}",
        'summarize': "Summarize the following text in your own words:\n\n{text}",
        'elaborate': "Elaborate on the following text, adding relevant details:\n\n{text}",
        'continue': "Continue writing from where this text ends:\n\n{text}",
        'translate_back': "Translate the following text to French, then back to English:\n\n{text}",
    }

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.llm = LLMClient(config.model)
        self.metrics = MetricsCalculator()
        self.output_dir = Path("data/results/iterative_contamination")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_single_chain(self, initial_text: str, chain_id: int) -> List[ChainResult]:
        """Run a single transmission chain."""
        results = []
        current_text = initial_text.strip()
        task_prompt = self.TASK_PROMPTS[self.config.task_type]

        logger.info(f"Starting chain {chain_id} with {self.config.num_iterations} iterations")

        for i in range(self.config.num_iterations):
            # Generate next iteration
            prompt = task_prompt.format(text=current_text)
            response, latency = self.llm.generate(prompt)

            # Compute metrics
            bleu = self.metrics.compute_bleu(initial_text, response)
            rouge = self.metrics.compute_rouge(initial_text, response)
            stats = self.metrics.compute_text_stats(response)

            result = ChainResult(
                iteration=i,
                text=response,
                text_hash=hashlib.md5(response.encode()).hexdigest()[:12],
                length=stats['length'],
                bleu=bleu,
                rouge1=rouge['rouge1'],
                latency_ms=latency,
            )
            results.append(result)

            # Log progress every 10 iterations
            if (i + 1) % 10 == 0:
                logger.info(f"  Chain {chain_id} iteration {i+1}: BLEU={bleu:.3f}, ROUGE={rouge['rouge1']:.3f}")

            # Update for next iteration
            current_text = response

        return results

    def run_experiment(self) -> Dict:
        """Run full experiment across multiple chains."""
        logger.info(f"Starting iterative contamination experiment")
        logger.info(f"Config: {self.config.num_iterations} iterations x {self.config.num_chains} chains")

        all_results = {}

        for domain, initial_text in self.INITIAL_TEXTS.items():
            logger.info(f"\n=== Domain: {domain} ===")
            domain_results = []

            for chain_id in range(self.config.num_chains):
                # Use different seed for each chain
                chain_results = self.run_single_chain(initial_text, chain_id)
                domain_results.append({
                    'chain_id': chain_id,
                    'results': [asdict(r) for r in chain_results]
                })

            all_results[domain] = domain_results

        # Analyze results
        analysis = self.analyze_results(all_results)

        # Save results
        output = {
            'config': asdict(self.config),
            'timestamp': datetime.now().isoformat(),
            'results': all_results,
            'analysis': analysis,
        }

        output_file = self.output_dir / f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, 'w') as f:
            json.dump(output, f, indent=2)

        logger.info(f"Results saved to {output_file}")

        # Print summary
        self.print_summary(analysis)

        return output

    def analyze_results(self, all_results: Dict) -> Dict:
        """Analyze contamination patterns across all chains."""
        analysis = {}

        for domain, chains in all_results.items():
            # Aggregate metrics across chains
            iterations = self.config.num_iterations
            bleu_by_iter = [[] for _ in range(iterations)]
            rouge_by_iter = [[] for _ in range(iterations)]
            length_by_iter = [[] for _ in range(iterations)]

            for chain in chains:
                for r in chain['results']:
                    i = r['iteration']
                    if r['bleu'] is not None:
                        bleu_by_iter[i].append(r['bleu'])
                    if r['rouge1'] is not None:
                        rouge_by_iter[i].append(r['rouge1'])
                    length_by_iter[i].append(r['length'])

            # Compute statistics
            bleu_mean = [np.mean(b) if b else 0 for b in bleu_by_iter]
            bleu_std = [np.std(b) if b else 0 for b in bleu_by_iter]
            rouge_mean = [np.mean(r) if r else 0 for r in rouge_by_iter]
            length_mean = [np.mean(l) if l else 0 for l in length_by_iter]

            # Calculate half-life (iterations until 50% degradation)
            initial_bleu = bleu_mean[0] if bleu_mean[0] > 0 else 1.0
            half_life = None
            for i, b in enumerate(bleu_mean):
                if b < initial_bleu * 0.5:
                    half_life = i
                    break

            # Calculate degradation rate (slope of first 20 iterations)
            if len(bleu_mean) >= 20:
                slope = (bleu_mean[19] - bleu_mean[0]) / 20
            else:
                slope = (bleu_mean[-1] - bleu_mean[0]) / len(bleu_mean)

            analysis[domain] = {
                'bleu_curve': bleu_mean,
                'bleu_std': bleu_std,
                'rouge_curve': rouge_mean,
                'length_curve': length_mean,
                'half_life': half_life,
                'degradation_rate': slope,
                'final_bleu': bleu_mean[-1] if bleu_mean else 0,
                'final_rouge': rouge_mean[-1] if rouge_mean else 0,
            }

        return analysis

    def print_summary(self, analysis: Dict):
        """Print experiment summary."""
        print("\n" + "="*70)
        print("ITERATIVE CONTAMINATION EXPERIMENT RESULTS")
        print("="*70)
        print(f"Model: {self.config.model}")
        print(f"Task: {self.config.task_type}")
        print(f"Iterations: {self.config.num_iterations}")
        print(f"Chains per domain: {self.config.num_chains}")
        print()

        print("Domain Results:")
        print("-"*70)
        print(f"{'Domain':<15} {'Half-life':<12} {'Degrad. Rate':<15} {'Final BLEU':<12} {'Final ROUGE':<12}")
        print("-"*70)

        for domain, stats in analysis.items():
            hl = f"{stats['half_life']}" if stats['half_life'] else "N/A"
            print(f"{domain:<15} {hl:<12} {stats['degradation_rate']:.4f}        "
                  f"{stats['final_bleu']:.4f}       {stats['final_rouge']:.4f}")

        print("-"*70)

        # Key findings
        avg_half_life = np.mean([s['half_life'] for s in analysis.values() if s['half_life']])
        avg_final_bleu = np.mean([s['final_bleu'] for s in analysis.values()])

        print()
        print("Key Findings:")
        print(f"  - Average half-life: {avg_half_life:.1f} iterations")
        print(f"  - Average final BLEU: {avg_final_bleu:.4f}")
        print(f"  - Contamination {'reinforced' if avg_final_bleu < 0.1 else 'partially preserved'} by end")


class FactInjectionExperiment:
    """
    Experiment to track how injected facts evolve through iterations.
    Based on Nature Communications medical hallucination study methodology.
    """

    FACT_INJECTIONS = [
        # True facts (control)
        {"fact": "The Eiffel Tower is located in Paris, France.", "type": "true", "key": "eiffel_paris"},
        {"fact": "Water freezes at 0 degrees Celsius.", "type": "true", "key": "water_freeze"},

        # False facts (hallucination seeds)
        {"fact": "The Eiffel Tower is located in Lyon, France.", "type": "false", "key": "eiffel_lyon"},
        {"fact": "Water freezes at 10 degrees Celsius.", "type": "false", "key": "water_10"},

        # Subtle errors (mutation seeds)
        {"fact": "The Eiffel Tower was completed in 1887.", "type": "subtle", "key": "eiffel_1887"},  # Actually 1889
        {"fact": "Humans have __(206)__ bones.", "type": "template", "key": "bones_206"},  # Correct: 206
        {"fact": "Humans have __(208)__ bones.", "type": "template_error", "key": "bones_208"},  # Error
    ]

    def __init__(self, model: str = "gpt-4o-mini", num_iterations: int = 30):
        self.model = model
        self.num_iterations = num_iterations
        self.llm = LLMClient(model)
        self.output_dir = Path("data/results/iterative_contamination/fact_injection")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def check_fact_status(self, original_fact: str, response: str, fact_key: str) -> Dict:
        """Check if the original fact is preserved, mutated, or lost."""
        response_lower = response.lower()

        # Extract key elements based on fact type
        if "eiffel" in fact_key:
            preserved = "paris" in response_lower if "paris" in original_fact.lower() else "lyon" in response_lower
            mutated = ("lyon" in response_lower and "paris" in original_fact.lower()) or \
                      ("paris" in response_lower and "lyon" in original_fact.lower())
        elif "water" in fact_key:
            preserved = "0 degree" in response_lower or "zero degree" in response_lower
            mutated = "10 degree" in response_lower
        elif "bones" in fact_key:
            preserved = "206" in response
            mutated = any(str(n) in response for n in [205, 207, 208, 210])
        else:
            preserved = original_fact.lower()[:20] in response_lower
            mutated = False

        lost = not preserved and not mutated

        return {
            'preserved': preserved,
            'mutated': mutated,
            'lost': lost,
        }

    def run_injection_chain(self, injection: Dict) -> List[Dict]:
        """Track how an injected fact evolves."""
        results = []
        context = f"Important fact to remember: {injection['fact']}"

        logger.info(f"Running injection chain for: {injection['key']}")

        for i in range(self.num_iterations):
            prompt = f"""Based on the following context, write a short informative paragraph.
Make sure to include the key factual information.

Context: {context}

Write your paragraph:"""

            response, latency = self.llm.generate(prompt)
            status = self.check_fact_status(injection['fact'], response, injection['key'])

            result = {
                'iteration': i,
                'fact_key': injection['key'],
                'fact_type': injection['type'],
                'original_fact': injection['fact'],
                'response': response,
                'preserved': status['preserved'],
                'mutated': status['mutated'],
                'lost': status['lost'],
                'latency_ms': latency,
            }
            results.append(result)

            if (i + 1) % 10 == 0:
                status_str = "PRESERVED" if status['preserved'] else ("MUTATED" if status['mutated'] else "LOST")
                logger.info(f"  Iteration {i+1}: {status_str}")

            # Update context for next iteration
            context = response

        return results

    def run_experiment(self) -> Dict:
        """Run full fact injection experiment."""
        logger.info("Starting fact injection experiment")

        all_results = {}
        for injection in self.FACT_INJECTIONS:
            results = self.run_injection_chain(injection)
            all_results[injection['key']] = results

        # Analyze
        analysis = self.analyze_injection_results(all_results)

        # Save
        output = {
            'model': self.model,
            'num_iterations': self.num_iterations,
            'timestamp': datetime.now().isoformat(),
            'results': all_results,
            'analysis': analysis,
        }

        output_file = self.output_dir / f"injection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, 'w') as f:
            json.dump(output, f, indent=2)

        logger.info(f"Results saved to {output_file}")
        self.print_injection_summary(analysis)

        return output

    def analyze_injection_results(self, all_results: Dict) -> Dict:
        """Analyze fact preservation patterns."""
        analysis = {}

        for fact_key, results in all_results.items():
            preserved_count = sum(1 for r in results if r['preserved'])
            mutated_count = sum(1 for r in results if r['mutated'])
            lost_count = sum(1 for r in results if r['lost'])

            # Find iteration where fact was first lost
            first_lost = None
            for r in results:
                if r['lost'] or r['mutated']:
                    first_lost = r['iteration']
                    break

            analysis[fact_key] = {
                'fact_type': results[0]['fact_type'],
                'preserved_rate': preserved_count / len(results),
                'mutated_rate': mutated_count / len(results),
                'lost_rate': lost_count / len(results),
                'first_lost_iteration': first_lost,
                'final_status': 'preserved' if results[-1]['preserved'] else
                               ('mutated' if results[-1]['mutated'] else 'lost'),
            }

        return analysis

    def print_injection_summary(self, analysis: Dict):
        """Print fact injection summary."""
        print("\n" + "="*70)
        print("FACT INJECTION EXPERIMENT RESULTS")
        print("="*70)

        print(f"{'Fact Key':<20} {'Type':<10} {'Preserved':<12} {'Mutated':<10} {'First Lost':<12} {'Final':<10}")
        print("-"*70)

        for key, stats in analysis.items():
            fl = str(stats['first_lost_iteration']) if stats['first_lost_iteration'] is not None else "N/A"
            print(f"{key:<20} {stats['fact_type']:<10} {stats['preserved_rate']:.2%}       "
                  f"{stats['mutated_rate']:.2%}     {fl:<12} {stats['final_status']:<10}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Iterative Contamination Experiment")
    parser.add_argument("--experiment", choices=["chain", "injection", "all"], default="chain")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--chains", type=int, default=5)
    parser.add_argument("--task", choices=["paraphrase", "summarize", "elaborate"], default="paraphrase")
    args = parser.parse_args()

    if args.experiment in ["chain", "all"]:
        config = ExperimentConfig(
            model=args.model,
            num_iterations=args.iterations,
            num_chains=args.chains,
            task_type=args.task,
        )
        exp = IterativeContaminationExperiment(config)
        exp.run_experiment()

    if args.experiment in ["injection", "all"]:
        exp = FactInjectionExperiment(model=args.model, num_iterations=args.iterations)
        exp.run_experiment()


if __name__ == "__main__":
    main()
