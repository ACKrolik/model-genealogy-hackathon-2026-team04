## Prior work for the fingerprint methods (verified citations)

### (a) Method 1: shared-mistake fingerprint

Method 1 treats teacher identification like detecting copying on an exam. The idea comes from two fields. In psychometrics, answer-copying indices test whether a suspected copier matches a source's answers more often than the per-item answer probabilities predict. In machine learning, error consistency asks whether two systems get the same inputs wrong more often than their accuracies predict. CAPA extends this to LLMs and also counts agreement on the same wrong option.

Several findings support the premise. Models from the same provider or with the same architecture often give the same wrong answer. In controlled distillation studies, students inherit their teacher's specific mistakes. CAPA itself was not built for lineage. Its authors exclude same-developer model pairs "to prevent confounding from distillation or continual training". That exclusion assumes shared training raises error similarity, but the paper does not measure it.

Four findings shape our design:
- **Shared errors.** Strong models make the same errors even across providers. A match on a common mistake is weak evidence, so scores must be calibrated against errors that all teachers share.
- **Training method.** Whether a student inherits a teacher's error depends on how it was trained. Plain fine-tuning on teacher samples passes the error on. Reverse-KL on-policy distillation blocks it.
- **Decoding.** Greedy decoding can miss inherited errors, so we should also score sampled outputs.
- **Weighting.** The optimal answer-copying index counts matches without weights. Item rarity enters only through the null mean and variance. Our rarity weighting is therefore a design choice to test, not something that paper proves.

- Geirhos, Meding, Wichmann (2020, NeurIPS). Beyond accuracy: quantifying trial-by-trial behaviour of CNNs and humans by measuring error consistency. arXiv:2006.16736. Defines error consistency, a kappa for whether two systems err on the same inputs beyond what their accuracies predict, and finds CNNs of different architectures highly error-consistent with each other.
- Goel et al. (2025). Great Models Think Alike and this Undermines AI Oversight. arXiv:2502.04313. Introduces CAPA, a chance-adjusted agreement score that counts two models choosing the same wrong option as similarity, and shows LLM judges favour models similar to themselves (average r = 0.84).
- Kim, Garg, Peng, Garg (2025, ICML). Correlated Errors in Large Language Models. arXiv:2506.07962. Across more than 350 LLMs, models that are both wrong often give the same wrong answer (60% on one leaderboard dataset), and shared provider and architecture drive this, though larger and more accurate models share errors even across providers.
- Li, Jiang, Wang, Zhang, Yuen (2026). ErrOPD: When Does On-Policy Distillation Transfer Teacher Errors? arXiv:2605.08737. Students fine-tuned on teacher samples reproduce an injected teacher formatting error at about the teacher's rate (19.2-23.2% vs 19.4-22.0% across six pairs), while reverse-KL on-policy distillation adds under 0.05 points.
- Zhang et al. (2026). HuluOPD: Unifying Heterogeneous Medical Specialists into One Lightweight Model with Unlabeled Prompts. arXiv:2611.32021. In a multi-specialist distillation study of medical vision-language models, when teacher and student are both wrong the students pick the teacher's wrong option in 72% and 65% of cases after distillation, up from 55% and 44% before.
- Romero, Riascos, Jara (2014). A derivation of the optimal answer-copying index and some applications. arXiv:1409.7675. Shows that, when per-item match probabilities are known, the most powerful test based on the match count rejects when there are many identical answers, and on Colombian national exams the best index conditions those probabilities on the source's answers (0.52-1.07 false flags per 1,000 copy-free pairs, nominal 1).

### (b) Method 2: output-idiosyncrasy classifier

Method 2 relies on the finding that LLM outputs carry model-specific traits that simple classifiers can detect. Embedding classifiers can tell model families apart with high accuracy. Cheap word, character and part-of-speech n-gram features also work.

Sun et al. find the signal is partly word-level, because it survives word shuffling. It is also partly semantic, because it stays above chance after summarization. They also show that fine-tuning on one model's outputs carries that model's traits over. Wadhwa et al. apply this idea directly to finding a student's teacher, using part-of-speech templates. Rawat et al. report a surface marker of the same kind: o1/o3 outputs overuse non-ASCII characters, and the excess persists in students distilled from o1.

Four caveats apply:
- **Indirect support.** None of these papers trains a classifier on teacher outputs and applies it unchanged to a student. Sun et al. train on the fine-tuned models' own outputs. Wadhwa et al. do not say clearly which outputs their classifier is trained on.
- **Base-model traces.** The student's own base model leaves traces that survive fine-tuning. A teacher classifier may therefore partly detect Gemma, Llama, gpt-oss or Apertus rather than the teacher. Calibrating within each base family should help.
- **Raw similarity fails.** Raw output similarity is close to chance for this task.
- **Identity leaks.** Jailbreak prompts can make a model contradict its own identity, which could be an extra feature. The source paper reports no precision figure for it.

- Sun, Yin, Xu, Kolter, Liu (2025, ICML). Idiosyncrasies in Large Language Models. arXiv:2502.12150. A fine-tuned text-embedding classifier identifies which of five chat LLMs wrote a response with 97.1% accuracy, and a base model fine-tuned separately on Llama and on Gemma outputs produces outputs separable at 98.9%.
- Wadhwa, Shaib, Amir, Wallace (2025, Findings of ACL). Who Taught You That? Tracing Teachers in Model Distillation. arXiv:2502.06659. Logistic regression over part-of-speech templates identifies a GPT-2 student's teacher among five candidates at 0.51-0.71 accuracy (chance 0.20), while raw similarity scores give about 0.52 AUC and teacher perplexity is unreliable.
- McGovern, Stureborg, Suhara, Alikaniotis (2024; GenAIDetect workshop at COLING 2025). Your Large Language Models Are Leaving Fingerprints. arXiv:2405.14057. Gradient-boosted classifiers over word, character and part-of-speech n-grams separate human, ChatGPT and Flan-T5 text at average F1 0.940, and the fingerprints hold within a model family (recall drop about 0.01) but not across families (drop about 0.62).
- Lee et al. (2025, ACL). Quantification of Large Language Model Distillation. arXiv:2501.12619. Uses jailbreak prompts to draw out identity contradictions, such as DeepSeek-V3 saying it was made by OpenAI and Qwen-Max saying it is Claude, and reports qualitatively that most LLMs show high distillation degrees except Claude, Doubao and Gemini.
- Suzuki, Ri, Takase (2025). Natural Fingerprints of Large Language Models. arXiv:2504.14871. Fingerprints come from training dynamics as well as data: models fine-tuned on Alpaca that differ only in data order or pretrained initialization are still separable at about 40% (chance 33.3%), and base-model traces persist through fine-tuning.

### (c) Provenance and distillation detection

A small body of work asks the direct question: which candidate model was this model's teacher or parent? The methods differ in what access they need:
- **Provenance testing** (Nikolic et al.) queries the candidate parent and unrelated control models.
- **Reference-based detection** (Rawat et al.) needs the student's token likelihoods and an earlier reference checkpoint from the same lineage. That breaks our isolation rule. Its authors say that identifying a teacher from a student in isolation "is highly challenging".
- **SCOUT** (Jang et al.) is closest to our setting. Like our methods, it uses only the student's text and the candidate teachers' text on shared prompts.

Wadhwa et al. (listed under method 2) first defined teacher attribution as a task. Two points carry over to method 1. First, SCOUT calibrates each student-to-teacher distance against the spread among the other candidates. Nikolic et al. use unrelated control models as a baseline. In our version, the 8 teachers act as controls for each other; this is our own extension. Second, Rawat et al. find that their method drops to 0% when it sees only R1 final answers without reasoning traces. Final answers alone may therefore be a weak signal for students distilled on reasoning traces.

- Jang, Kim, Oh, Hwang, Ok (2026). Retrospective Distillation Attribution via Normalized Response Similarity. arXiv:2609.32749. Their method, SCOUT, uses only output text, part-of-speech 3-5-gram profiles calibrated against the other candidates, and abstention on small margins; it identifies the teacher for 18/19 math and 15/19 conversation students with 0/19 false accepts once the true teacher is removed, finds the teacher for 12/12 public DeepSeek-R1 descendants, and reports that teacher signatures persist through later DPO and RL.
- Rawat et al. (2026). Reference-Based Distillation Detection in LLMs. arXiv:2607.09692. Scoring each candidate teacher's outputs by how much better the student explains them than an earlier reference checkpoint does reaches 100% aggregate accuracy on controlled teachers and on 7 real distills, while reference-free baselines are inconsistent (raw likelihood 28.6% / 0.0% / 0.0% across three teachers, chance 25%).
- Nikolic, Baluta, Saxena (2025). Model Provenance Testing for Large Language Models. arXiv:2502.00706. A black-box test of whether one model is derived from another, which compares first-token agreement against unrelated control models with multiple hypothesis testing, reaches 90-95% precision and 80-90% recall over more than 600 models.

### (d) What is new in our approach

Prior work covers the parts of our approach but, as far as we found, not this combination:
- Error-agreement metrics (Geirhos et al., Goel et al., Kim et al.) measure similarity between models. They were not built to find a teacher.
- Distillation studies (Li et al., Zhang et al.) show that students inherit mistakes, in controlled setups with one known teacher.
- Teacher-attribution methods (Wadhwa et al., Jang et al.) rely mainly on style and syntax, not on answer content.

Method 1 scores how often a student reproduces each teacher's specific wrong answers on prompts where the 8 teachers disagree. We compute this separately for each capability and for each checkpoint, using only that checkpoint's outputs and the teachers' outputs. None of the papers we checked attributes teachers per capability. That matters here, because a student may have been distilled from different teachers for different skills. Method 2 serves as an independent check based on style.

We expect any gain to be modest. It depends on:
- calibrating against errors that all strong models share;
- controlling for traces of each student's base model;
- how the students were distilled.

We will also run two checks suggested by this literature. We will compare rarity weighting with a plain count of matches conditioned on the teacher's answers. We will score sampled outputs as well as greedy ones.

Dropped citations (unverified): none.
