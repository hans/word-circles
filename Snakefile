import json
import os

configfile: "config.yaml"

OUT = config["out_dir"]
DATA = config["data_dir"]
TP = config["third_party_dir"]
SPLITS = ["dev", "test", "train"]
FIG6_METHODS = ["gold_syllables", "dissim"] + [f"roseg_{e}_{v}" for e in ("cpca", "leace")
                                               for v in ("selected", "no_threshold")]
CACHE = config["cache_dir"] or f"{OUT}/cache"
FEAT = config["features"]
LS_SPLIT = config["librispeech"]["splits"]
HUBERT_MODELS = ["hubert-base-ls960"] + [f"hubert-base-random-s{s}" for s in FEAT["random_seeds"]]
EVAL_MODELS = HUBERT_MODELS + ["logmel"]
W2V2 = config["w2v2"]
W2V2_MODEL = W2V2["model"].split("/")[-1]
# A peak-normalised run (abstractography's TIMIT audio gain) keeps its caches and outputs apart from the default run.
W2V2_TAG = "" if W2V2["peak_normalise"] is None else f"-peak{round(W2V2['peak_normalise'] * 100)}"
W2V2_OUT_TAG = f"-{W2V2_MODEL}{W2V2_TAG}"
W2V2_OUT = f"{OUT}/w2v2{W2V2_OUT_TAG}"
GRADED_OUT = f"{OUT}/graded{W2V2_OUT_TAG}"
ABST = config["abstractography"]
TD = f"{W2V2_OUT}/train-dev"
TD_CFG = config["train_dev"]
W2V2_PEAK = "" if W2V2["peak_normalise"] is None else f"--peak {W2V2['peak_normalise']}"


def cache_manifest(model, split):
    return f"{CACHE}/{model}/Librispeech/{LS_SPLIT[split]}/manifest.toml"


def w2v2_cache(corpus, name="manifest.toml"):
    return f"{config['w2v2']['cache_dir'] or CACHE}/{W2V2_MODEL}-causal{W2V2_TAG}/{corpus}/{name}"


def model_layers(model):
    return [0] if model == "logmel" else FEAT["layers_eval"]


def layers_csv(layers):
    return ",".join(str(layer) for layer in layers)


wildcard_constraints:
    split="dev|test|train",
    method="[a-z0-9_]+?",
    seed=r"\d+",
    est="cpca|leace",
    layer=r"\d+",
    corpus="train|devfull|timit",
    bcorpus="timit|librispeech",
    metric_type="dissimilarity|norm_trajectory",
    tdsplit="train|devfull",


rule all:
    input:
        f"{OUT}/scores/gold_syllables_dev.csv",
        f"{OUT}/scores/fig6/gold_syllables_dev.csv",
        expand(f"{OUT}/utts/{{split}}.txt", split=SPLITS),
        [cache_manifest(m, s) for m in EVAL_MODELS for s in ("dev", "test")],
        [cache_manifest(m, "train") for m in HUBERT_MODELS],
        f"{OUT}/tables/sec2_metrics.csv",
        f"{OUT}/figures/fig3.pdf",
        f"{OUT}/figures/fig2",
        expand(f"{OUT}/tables/roseg/{{est}}_{{model}}.csv", est=["cpca", "leace"], model=HUBERT_MODELS),
        expand(f"{OUT}/scores/dissim_{{split}}.csv", split=["dev", "test"]),
        f"{OUT}/scores/kaldi/dissim_test.csv",
        f"{OUT}/figures/fig6.png",
        f"{OUT}/reports/replication_report.ipynb",
        [f"{OUT}/tables/dissim_retune.csv"] if config["dissim"]["retune"] else [],
        expand(f"{GRADED_OUT}/train-tuned/timit/roseg_{{est}}_frame_graded_scores.parquet", est=W2V2["estimators"]),
        f"{OUT}/graded-baselines-timit/summary.json",
        f"{OUT}/graded-baselines-timit/boundary_scores.csv",
        [f"{W2V2_OUT}/parity.json"] if W2V2["reference_npz_dir"] else [],


rule fetch_third_party:
    output:
        directory(f"{TP}/{{name}}"),
    params:
        url=lambda w: config["third_party"][w.name]["url"],
        rev=lambda w: config["third_party"][w.name]["rev"],
    shell:
        "git clone --quiet {params.url} {output} && git -C {output} checkout --quiet {params.rev}"


rule fetch_textgrids:
    input:
        wtt=f"{TP}/wtt",
    output:
        directory(f"{DATA}/textgrids/{{split}}"),
    wildcard_constraints:
        split="dev|test",
    params:
        tarball=lambda w, input: f"{input.wtt}/alignments/Librispeech-Simon-flatten/"
        f"{config['librispeech']['splits'][w.split]}-flatten.tar.gz",
    shell:
        "mkdir -p {output} && tar --warning=no-unknown-keyword -xzf {params.tarball} -C {output} --strip-components=1 --wildcards '*.TextGrid'"


rule fetch_audio:
    output:
        directory(f"{DATA}/audio/{{split}}"),
    wildcard_constraints:
        split="dev|test",
    params:
        url=lambda w: f"{config['librispeech']['url']}/{config['librispeech']['splits'][w.split]}.tar.gz",
    shell:
        "mkdir -p {output} && curl -sSfL {params.url} | tar -xz -C {output} --strip-components=2"


# Stream the 6.4 GB train-clean-100 tarball once, keeping only the 10 h sample
# the authors' Kaldi alignments cover (2834 utterances, ~1 GB of FLAC).
rule fetch_train_audio:
    input:
        wtt=f"{TP}/wtt",
    output:
        members=f"{DATA}/audio/train.members",
        audio=directory(f"{DATA}/audio/train"),
    params:
        url=f"{config['librispeech']['url']}/{config['librispeech']['splits']['train']}.tar.gz",
        ali=lambda w, input: f"{input.wtt}/{config['alignments']['train']}",
    shell:
        "python -m word_circles.data tar-members {params.ali} LibriSpeech/train-clean-100 > {output.members}"
        " && mkdir -p {output.audio}"
        " && curl -sSfL {params.url} | tar -xz -C {output.audio} --strip-components=2 -T {output.members}"


rule select_train_utterances:
    input:
        wtt=f"{TP}/wtt",
    output:
        f"{OUT}/utts/train.txt",
    params:
        ali=lambda w, input: f"{input.wtt}/{config['alignments']['train']}",
        n_utts=config["n_utts"],
        expected=config["expected_utts"]["train"],
    shell:
        "python -m word_circles.data select-ali-utterances {params.ali} {output}"
        " --n-utts {params.n_utts} --expected {params.expected}"


rule select_utterances:
    input:
        textgrids=f"{DATA}/textgrids/{{split}}",
    output:
        f"{OUT}/utts/{{split}}.txt",
        directory(f"{OUT}/refs/{{split}}"),
    wildcard_constraints:
        split="dev|test",
    params:
        n_utts=config["n_utts"],
        expected=lambda w: config["expected_utts"][w.split],
    shell:
        "python -m word_circles.data select-utterances {input.textgrids} {output[0]} {output[1]}"
        " --n-utts {params.n_utts} --expected {params.expected}"


rule gold_syllables:
    input:
        refs=f"{OUT}/refs/{{split}}",
    output:
        f"{OUT}/predictions/gold_syllables_{{split}}.json",
    shell:
        "python -m word_circles.gold {input.refs} {output}"


rule score:
    input:
        predictions=f"{OUT}/predictions/{{method}}_{{split}}.json",
        refs=f"{OUT}/refs/{{split}}",
        evaluator=f"{TP}/evaluation",
    output:
        scores=f"{OUT}/scores/{{method}}_{{split}}.csv",
        empty=f"{OUT}/scores/{{method}}_{{split}}.empty.json",
    shell:
        "python -m word_circles.evaluation {input.predictions} {input.refs} {input.evaluator}"
        " {output.scores} {output.empty} --method {wildcards.method}"


rule kaldi_refs:
    input:
        wtt=f"{TP}/wtt",
        utts=f"{OUT}/utts/{{split}}.txt",
    output:
        directory(f"{OUT}/refs_kaldi/{{split}}"),
    wildcard_constraints:
        split="dev|test",
    params:
        ali=lambda w, input: f"{input.wtt}/{config['alignments'][w.split]}",
    shell:
        "python -m word_circles.kaldi_textgrid {params.ali} {input.utts} {output}"


rule score_kaldi:
    input:
        predictions=f"{OUT}/predictions/{{method}}_test.json",
        refs=f"{OUT}/refs_kaldi/test",
        evaluator=f"{TP}/evaluation",
    output:
        scores=f"{OUT}/scores/kaldi/{{method}}_test.csv",
        empty=f"{OUT}/scores/kaldi/{{method}}_test.empty.json",
    shell:
        "python -m word_circles.evaluation {input.predictions} {input.refs} {input.evaluator}"
        " {output.scores} {output.empty} --method {wildcards.method}"


rule score_fig6:
    input:
        predictions=f"{OUT}/predictions/{{method}}_dev.json",
        refs=f"{OUT}/refs/dev",
        evaluator=f"{TP}/evaluation",
    output:
        f"{OUT}/scores/fig6/{{method}}_dev.csv",
    shell:
        "python -m word_circles.fig6 {input.predictions} {input.refs} {input.evaluator} {output}"
        " --method {wildcards.method}"


rule random_weights:
    output:
        f"{DATA}/weights/hubert-base-random-s{{seed}}.safetensors",
    params:
        revision=FEAT["hf_revision"],
    shell:
        "python -m word_circles.features random-weights --seed {wildcards.seed} --revision {params.revision} {output}"


def extract_inputs(w):
    split = {v: k for k, v in LS_SPLIT.items()}[w.lsplit]
    inputs = {"audio": f"{DATA}/audio/{split}", "utts": f"{OUT}/utts/{split}.txt"}
    if w.model.startswith("hubert-base-random-s"):
        inputs["weights"] = f"{DATA}/weights/{w.model}.safetensors"
    return inputs


rule extract_features:
    input:
        unpack(extract_inputs),
    output:
        f"{CACHE}/{{model}}/Librispeech/{{lsplit}}/manifest.toml",
    params:
        weights=lambda w, input: f"--weights {input.weights}" if "weights" in input.keys() else "",
        layers=lambda w: "0" if w.model == "logmel"
        else layers_csv(FEAT["layers_train"] if w.lsplit == LS_SPLIT["train"] else FEAT["layers_eval"]),
        cache_dir=lambda w, output: os.path.dirname(output[0]),
        device=lambda w: "cpu" if w.model == "logmel" else FEAT["device"],
    resources:
        gpu=lambda w: 0 if w.model == "logmel" else 1,
    shell:
        "python -m word_circles.features extract --model {wildcards.model} {params.weights}"
        " --revision {FEAT[hf_revision]} --do-normalize {FEAT[do_normalize]} --device {params.device}"
        " --layers {params.layers} {input.audio} {input.utts} {params.cache_dir}"


rule labels:
    input:
        wtt=f"{TP}/wtt",
        utts=f"{OUT}/utts/{{split}}.txt",
        manifest=lambda w: cache_manifest("hubert-base-ls960", w.split),
    output:
        ali=f"{OUT}/alignments/{{split}}-word.ali",
        stats=f"{OUT}/alignments/{{split}}-word.clip.json",
    params:
        ali=lambda w, input: f"{input.wtt}/{config['alignments'][w.split]}",
    shell:
        "python -m word_circles.labels {params.ali} {input.utts} {input.manifest} {output.ali} {output.stats}"


rule sec2_fit:
    input:
        wtt=f"{TP}/wtt",
        manifest=lambda w: cache_manifest(w.model, "dev"),
        ali=f"{OUT}/alignments/dev-word.ali",
    output:
        directory(f"{OUT}/sec2/subspaces/{{model}}"),
    params:
        layers=lambda w: layers_csv(model_layers(w.model)),
        cache=lambda w, input: os.path.dirname(input.manifest),
        cfg=config["sec2"],
    shell:
        "python {input.wtt}/scripts/fit_temporal_subspace.py --input-feature-dir {params.cache}"
        " --alignment-path {input.ali} --layer-id {params.layers} --estimator Z_CPCA --annotation-unit word"
        " --min-dur {params.cfg[min_dur]} --max-dur {params.cfg[max_dur]}"
        " --low-freq-threshold {params.cfg[low_freq_threshold]} --output-dir {output}"


rule sec2_metrics:
    input:
        wtt=f"{TP}/wtt",
        fits=f"{OUT}/sec2/subspaces/{{model}}",
        dev=lambda w: cache_manifest(w.model, "dev"),
        test=lambda w: cache_manifest(w.model, "test"),
        dev_ali=f"{OUT}/alignments/dev-word.ali",
        test_ali=f"{OUT}/alignments/test-word.ali",
    output:
        f"{OUT}/sec2/metrics/{{model}}/score.csv",
    params:
        dev=lambda w, input: os.path.dirname(input.dev),
        test=lambda w, input: os.path.dirname(input.test),
    threads: 4
    shell:
        "python {input.wtt}/scripts/evaluate_temporal_metrics.py --subspace-dir {input.fits}"
        " --train-feature-dir {params.dev} --test-feature-dir {params.test}"
        " --train-alignment-path {input.dev_ali} --test-alignment-path {input.test_ali}"
        " --output-dir $(dirname {output}) --output-csv {output} --model-name {wildcards.model}"
        " --evaluation-level mean --n-jobs {threads}"


rule sec2_table:
    input:
        wtt=f"{TP}/wtt",
        scores=expand(f"{OUT}/sec2/metrics/{{model}}/score.csv", model=EVAL_MODELS),
    output:
        f"{OUT}/tables/sec2_metrics.csv",
    shell:
        "python {input.wtt}/scripts/gather_temporal_metrics.py --output-path {output} {input.scores}"


rule sec2_trajectories:
    input:
        wtt=f"{TP}/wtt",
        fits=f"{OUT}/sec2/subspaces/{{model}}",
    output:
        directory(f"{OUT}/figures/trajectories/{{model}}"),
    shell:
        "MPLBACKEND=Agg python {input.wtt}/scripts/plot_temporal_trajectories.py --input-dir {input.fits}"
        " --output-dir {output} --model-name {wildcards.model}"


rule fig2:
    input:
        table=f"{OUT}/tables/sec2_metrics.csv",
        plots=expand(f"{OUT}/figures/trajectories/{{model}}", model=EVAL_MODELS),
    output:
        directory(f"{OUT}/figures/fig2"),
    shell:
        "python -m word_circles.sec2 fig2 {input.table} {OUT}/figures/trajectories {output}"


rule fig3:
    input:
        f"{OUT}/tables/sec2_metrics.csv",
    output:
        pdf=f"{OUT}/figures/fig3.pdf",
        png=f"{OUT}/figures/fig3.png",
    shell:
        "MPLBACKEND=Agg python -m word_circles.sec2 fig3 {input} {output.pdf}"
        " && MPLBACKEND=Agg python -m word_circles.sec2 fig3 {input} {output.png}"


def roseg_subspace(est, model):
    return f"{OUT}/roseg/subspaces/{est}/{model}/{config['roseg']['layer']}"


rule roseg_fit_cpca:
    input:
        wtt=f"{TP}/wtt",
        manifest=lambda w: cache_manifest(w.model, "train"),
        ali=f"{OUT}/alignments/train-word.ali",
    output:
        directory(f"{OUT}/roseg/subspaces/cpca/{{model}}/{config['roseg']['layer']}"),
    params:
        cache=lambda w, input: os.path.dirname(input.manifest),
        cfg=config["sec2"],
        layer=config["roseg"]["layer"],
    shell:
        "python {input.wtt}/scripts/fit_temporal_subspace.py --input-feature-dir {params.cache}"
        " --alignment-path {input.ali} --layer-id {params.layer} --estimator Z_CPCA --annotation-unit word"
        " --min-dur {params.cfg[min_dur]} --max-dur {params.cfg[max_dur]}"
        " --low-freq-threshold {params.cfg[low_freq_threshold]} --output-dir {output}"


rule roseg_fit_leace:
    input:
        manifest=lambda w: cache_manifest(w.model, "train"),
        ali=f"{OUT}/alignments/train-word.ali",
    output:
        directory(f"{OUT}/roseg/subspaces/leace/{{model}}/{config['roseg']['layer']}"),
    params:
        cache=lambda w, input: os.path.dirname(input.manifest),
        cfg=config["sec2"],
        layer=config["roseg"]["layer"],
    shell:
        "python -m word_circles.roseg fit-leace {params.cache} {input.ali} {output} --layer {params.layer}"
        " --min-dur {params.cfg[min_dur]} --max-dur {params.cfg[max_dur]}"
        " --low-freq-threshold {params.cfg[low_freq_threshold]}"


rule roseg_tune:
    input:
        subspace=lambda w: roseg_subspace(w.est, w.model),
        dev=lambda w: cache_manifest(w.model, "dev"),
        utts=f"{OUT}/utts/dev.txt",
        refs=f"{OUT}/refs/dev",
        evaluator=f"{TP}/evaluation",
    output:
        grid=f"{OUT}/roseg/tune/{{est}}/{{model}}/grid.csv",
        selection=f"{OUT}/roseg/tune/{{est}}/{{model}}/selection.json",
    params:
        cache=lambda w, input: os.path.dirname(input.dev),
        grid=lambda w: "" if config["roseg"]["grid"] is None
        else "--grid '" + json.dumps(config["roseg"]["grid"]) + "'",
    shell:
        "python -m word_circles.roseg tune {input.subspace} {params.cache} {input.utts} {input.refs}"
        " {input.evaluator} {output.grid} {output.selection} {params.grid}"


rule roseg_report:
    input:
        subspace=lambda w: roseg_subspace(w.est, w.model),
        selection=f"{OUT}/roseg/tune/{{est}}/{{model}}/selection.json",
        dev=lambda w: cache_manifest(w.model, "dev"),
        test=lambda w: cache_manifest(w.model, "test"),
        dev_utts=f"{OUT}/utts/dev.txt",
        test_utts=f"{OUT}/utts/test.txt",
        dev_refs=f"{OUT}/refs/dev",
        test_refs=f"{OUT}/refs/test",
        kaldi_refs=f"{OUT}/refs_kaldi/test",
        evaluator=f"{TP}/evaluation",
    output:
        f"{OUT}/tables/roseg/{{est}}_{{model}}.csv",
    params:
        dev=lambda w, input: os.path.dirname(input.dev),
        test=lambda w, input: os.path.dirname(input.test),
        kind=lambda w: "trained" if w.model == "hubert-base-ls960" else "untrained",
    shell:
        "python -m word_circles.roseg report {input.subspace} {input.selection} {params.dev} {params.test}"
        " {input.dev_utts} {input.test_utts} {input.dev_refs} {input.test_refs} {input.evaluator} {output}"
        " --estimator {wildcards.est} --authors-check {params.kind} --kaldi-refs {input.kaldi_refs}"


rule roseg_predictions:
    """Dev predictions of the trained model's selected config and its theta = pi partner (Fig 6)."""
    input:
        subspace=roseg_subspace("{est}", "hubert-base-ls960"),
        selection=f"{OUT}/roseg/tune/{{est}}/hubert-base-ls960/selection.json",
        dev=cache_manifest("hubert-base-ls960", "dev"),
        utts=f"{OUT}/utts/dev.txt",
    output:
        f"{OUT}/predictions/roseg_{{est}}_{{variant}}_dev.json",
    wildcard_constraints:
        variant="selected|no_threshold",
    params:
        cache=lambda w, input: os.path.dirname(input.dev),
    shell:
        "python -m word_circles.roseg predict {input.subspace} {input.selection} {wildcards.variant}"
        " {params.cache} {input.utts} {output}"


rule dissim:
    input:
        manifest=lambda w: cache_manifest("hubert-base-ls960", w.split),
        utts=f"{OUT}/utts/{{split}}.txt",
    output:
        f"{OUT}/predictions/dissim_{{split}}.json",
    params:
        cache=lambda w, input: os.path.dirname(input.manifest),
        cfg=config["dissim"],
    shell:
        "python -m word_circles.dissim predict {params.cache} {input.utts} {output} --layer {params.cfg[layer]}"
        " --window {params.cfg[window]} --prominence {params.cfg[prominence]}"


rule dissim_retune:
    input:
        dev=cache_manifest("hubert-base-ls960", "dev"),
        test=cache_manifest("hubert-base-ls960", "test"),
        dev_utts=f"{OUT}/utts/dev.txt",
        test_utts=f"{OUT}/utts/test.txt",
        dev_refs=f"{OUT}/refs/dev",
        test_refs=f"{OUT}/refs/test",
        evaluator=f"{TP}/evaluation",
    output:
        f"{OUT}/tables/dissim_retune.csv",
    params:
        dev=lambda w, input: os.path.dirname(input.dev),
        test=lambda w, input: os.path.dirname(input.test),
    shell:
        "python -m word_circles.dissim retune {params.dev} {params.test} {input.dev_utts} {input.test_utts}"
        " {input.dev_refs} {input.test_refs} {input.evaluator} {output} --layer {config[dissim][layer]}"


rule fig6:
    input:
        expand(f"{OUT}/scores/fig6/{{method}}_dev.csv", method=FIG6_METHODS),
    output:
        f"{OUT}/figures/fig6.png",
    shell:
        "MPLBACKEND=Agg python -m word_circles.fig6_plot {output} {input}"


rule replication_report:
    input:
        notebook="notebooks/replication_report.py",
        roseg=expand(f"{OUT}/tables/roseg/{{est}}_{{model}}.csv", est=["cpca", "leace"], model=HUBERT_MODELS),
        sec2=f"{OUT}/tables/sec2_metrics.csv",
        fig3=f"{OUT}/figures/fig3.png",
        sec2_fits=expand(f"{OUT}/sec2/subspaces/{{model}}", model=HUBERT_MODELS),
        fig6=f"{OUT}/figures/fig6.png",
        gold=f"{OUT}/scores/gold_syllables_dev.csv",
        dissim=expand(f"{OUT}/scores/dissim_{{split}}.csv", split=["dev", "test"]),
        kaldi=f"{OUT}/scores/kaldi/dissim_test.csv",
        retune=[f"{OUT}/tables/dissim_retune.csv"] if config["dissim"]["retune"] else [],
    output:
        f"{OUT}/reports/replication_report.ipynb",
    params:
        parameters=lambda w: json.dumps({"out_dir": OUT, "random_models": HUBERT_MODELS[1:],
                                         "is_full_run": config["n_utts"] is None}),
    shell:
        "python -m word_circles.notebook {input.notebook} {output} --parameters '{params.parameters}'"


# ── Graded RoSeg confidence on TIMIT (abstractography) ────────────────────────
# Causal wav2vec2 (w2v2.model); CPCA/LEACE fit per layer on the LibriSpeech train
# sample. W is tuned on train and the curves exported in the train-dev section below.


rule w2v2_select_train:
    input:
        f"{OUT}/utts/train.txt",
    output:
        f"{W2V2_OUT}/utts/train.txt",
    shell:
        "python -m word_circles.causal select-first {input} {output} --n-utts {W2V2[n_utts][train]}"


rule w2v2_select_devfull:
    """All of dev-clean, the split every train-tuned method is scored on."""
    input:
        f"{OUT}/utts/dev.txt",
    output:
        f"{W2V2_OUT}/utts/devfull.txt",
    shell:
        "python -m word_circles.causal select-first {input} {output}"


rule w2v2_select_timit:
    input:
        dataset=W2V2["timit_dataset"],
        stems=W2V2["timit_stems"],
    output:
        f"{W2V2_OUT}/utts/timit.txt",
    shell:
        "python -m word_circles.causal select-timit {input.dataset} {input.stems} {output}"
        " --n-utts {W2V2[n_utts][timit]} --expected {W2V2[timit_expected]}"


rule w2v2_extract:
    input:
        source=lambda w: W2V2["timit_dataset"] if w.corpus == "timit" else f"{DATA}/audio/{w.corpus.removesuffix('full')}",
        utts=f"{W2V2_OUT}/utts/{{corpus}}.txt",
    output:
        manifest=w2v2_cache("{corpus}"),
        h5=w2v2_cache("{corpus}", "features.h5"),
    log:
        f"{W2V2_OUT}/logs/extract_{{corpus}}.log",
    params:
        command=lambda w: "extract-timit" if w.corpus == "timit" else "extract-ls",
        cache_dir=lambda w, output: os.path.dirname(output.manifest),
        layers=layers_csv(W2V2["layers"]),
    resources:
        gpu=1,
    shell:
        "python -m word_circles.causal {params.command} --model {W2V2[model]} --revision {W2V2[hf_revision]} --device {W2V2[device]}"
        " --batch-size {W2V2[batch_size]} {W2V2_PEAK} --layers {params.layers} {input.source} {input.utts} {params.cache_dir}"
        " 2> {log}"


rule w2v2_labels:
    """The train sample's word alignment from the HF dataset, like every other split's annotations here."""
    input:
        dataset=TD_CFG["datasets"]["train"],
        utts=f"{W2V2_OUT}/utts/train.txt",
        manifest=w2v2_cache("train"),
    output:
        ali=f"{W2V2_OUT}/alignments/train-word.ali",
        stats=f"{W2V2_OUT}/alignments/train-word.clip.json",
    shell:
        "python -m word_circles.labels hf-ali {input.dataset} {input.utts} {input.manifest} {output.ali} {output.stats}"


rule w2v2_fit_cpca:
    input:
        wtt=f"{TP}/wtt",
        manifest=w2v2_cache("train"),
        ali=f"{W2V2_OUT}/alignments/train-word.ali",
    output:
        directory(f"{W2V2_OUT}/roseg/subspaces/cpca/{{layer}}"),
    params:
        cache=lambda w, input: os.path.dirname(input.manifest),
        cfg=config["sec2"],
    shell:
        "python -m word_circles.roseg fit-cpca {input.wtt} {params.cache} {input.ali} {output}"
        " --layer {wildcards.layer} --min-dur {params.cfg[min_dur]} --max-dur {params.cfg[max_dur]}"
        " --low-freq-threshold {params.cfg[low_freq_threshold]}"


rule w2v2_fit_leace:
    input:
        manifest=w2v2_cache("train"),
        ali=f"{W2V2_OUT}/alignments/train-word.ali",
    output:
        directory(f"{W2V2_OUT}/roseg/subspaces/leace/{{layer}}"),
    params:
        cache=lambda w, input: os.path.dirname(input.manifest),
        cfg=config["sec2"],
    shell:
        "python -m word_circles.roseg fit-leace {params.cache} {input.ali} {output} --layer {wildcards.layer}"
        " --min-dur {params.cfg[min_dur]} --max-dur {params.cfg[max_dur]}"
        " --low-freq-threshold {params.cfg[low_freq_threshold]}"


def baseline_cfg(corpus):
    """TIMIT's baseline config; LibriSpeech's are the train-dev splits: train on the train sample, score all of
    dev-clean. The stem lists are the model-independent ones the w2v2 lists copy, so every model shares one set of
    baselines; `td_baselines` checks them against each model's references."""
    if corpus == "librispeech":
        return {"dataset": TD_CFG["datasets"]["train"], "train_stems": f"{OUT}/utts/train.txt",
                "eval_dataset": TD_CFG["datasets"]["devfull"], "eval_stems": f"{OUT}/utts/dev.txt"}
    return config["baselines"][corpus]


def baseline_dataset(corpus):
    return baseline_cfg(corpus)["dataset"]


def baseline_eval_dataset(corpus):
    """The dataset to score: `eval_dataset`, else the training `dataset` itself (TIMIT holds out stems)."""
    return baseline_cfg(corpus).get("eval_dataset", baseline_dataset(corpus))


def baseline_train_stems(corpus):
    """Stems the LM trains on: `train_stems`, else [] (every utterance of the dataset)."""
    stems = baseline_cfg(corpus).get("train_stems")
    return [stems] if stems else []


def baseline_stems(corpus):
    return baseline_cfg(corpus)["eval_stems"]


rule baselines_b3_tune:
    input:
        train=lambda w: baseline_dataset(w.bcorpus),
        train_stems=lambda w: baseline_train_stems(w.bcorpus),
        stems=lambda w: baseline_stems(w.bcorpus),
    output:
        f"{OUT}/graded-baselines-{{bcorpus}}/b3_tune.json",
    params:
        train_stems=lambda w, input: f"--train-stems {input.train_stems[0]}" if input.train_stems else "",
    shell:
        "python -m word_circles.baselines tune --corpus {wildcards.bcorpus} --train {input.train}"
        " {params.train_stems} --eval-stems {input.stems} {output}"


rule baselines_graded:
    input:
        train=lambda w: baseline_dataset(w.bcorpus),
        train_stems=lambda w: baseline_train_stems(w.bcorpus),
        eval=lambda w: baseline_eval_dataset(w.bcorpus),
        stems=lambda w: baseline_stems(w.bcorpus),
        tune=f"{OUT}/graded-baselines-{{bcorpus}}/b3_tune.json",
    output:
        f"{OUT}/graded-baselines-{{bcorpus}}/summary.json",
        expand(f"{OUT}/graded-baselines-{{{{bcorpus}}}}/{{model}}_{{kind}}_frame_graded_scores.parquet",
               model=["b3", "b4"], kind=["prior", "posterior"]),
        expand(f"{OUT}/graded-baselines-{{{{bcorpus}}}}/{{model}}_phones.parquet", model=["b3", "b4"]),
    params:
        out_dir=lambda w, output: os.path.dirname(output[0]),
        layers=layers_csv(W2V2["layers"]),
        train_stems=lambda w, input: f"--train-stems {input.train_stems[0]}" if input.train_stems else "",
    shell:
        "python -m word_circles.baselines export --corpus {wildcards.bcorpus} --train {input.train}"
        " {params.train_stems} --eval {input.eval} --eval-stems {input.stems} --tune {input.tune} --layers {params.layers}"
        " {params.out_dir}"


rule baselines_timit_refs:
    """`words` TextGrids from TIMIT's word times, the eval stems alternating between dev (tuning) and test."""
    input:
        dataset=lambda w: baseline_dataset("timit"),
        stems=lambda w: baseline_stems("timit"),
    output:
        dev=directory(f"{OUT}/graded-baselines-timit/refs/dev"),
        test=directory(f"{OUT}/graded-baselines-timit/refs/test"),
    params:
        out_dir=lambda w, output: os.path.dirname(output.dev),
    shell:
        "python -m word_circles.baseline_eval timit-refs {input.dataset} {input.stems} {params.out_dir}"


rule baselines_boundary_scores:
    """TIMIT boundary P/R/F1, OS, R-value and token F1 of B3/B4 (prior, posterior, gap) tuned on dev, scored on dev
    and test. LibriSpeech's are in `td_baselines`."""
    input:
        phones=expand(f"{OUT}/graded-baselines-timit/{{model}}_phones.parquet", model=["b3", "b4"]),
        dev_refs=f"{OUT}/graded-baselines-timit/refs/dev",
        test_refs=f"{OUT}/graded-baselines-timit/refs/test",
        evaluator=f"{TP}/evaluation",
    output:
        f"{OUT}/graded-baselines-timit/boundary_scores.csv",
    params:
        out_dir=lambda w, output: os.path.dirname(output[0]),
    shell:
        "python -m word_circles.baseline_eval report --phones {input.phones} --dev-refs {input.dev_refs}"
        " --test-refs {input.test_refs} --evaluator {input.evaluator} {params.out_dir}"


rule w2v2_parity:
    input:
        timit=w2v2_cache("timit"),
        utts=f"{W2V2_OUT}/utts/timit.txt",
    output:
        f"{W2V2_OUT}/parity.json",
    params:
        cache=lambda w, input: os.path.dirname(input.timit),
        layers=layers_csv(W2V2["layers"]),
    shell:
        "python -m word_circles.causal parity {params.cache} {W2V2[reference_npz_dir]} {input.utts} {output}"
        " --layers {params.layers}"


# ── Tune on train, score on dev: graded RoSeg and abstractography's measures ─
# Every method tunes on the 10 h train sample and is scored on all of dev-clean (`devfull`) with the pinned
# evaluator against words TextGrids from the HF datasets' alignments. Design:
# docs/superpowers/plans/2026-12-15-train-tuned-dev-eval.md. Logs (progress bars) are in {TD}/logs/.


def abst(command):
    return f"python -m word_circles.abstractography {command} --abstractography {ABST['dir']}"


rule td_inputs:
    """A split's audio-free HF metadata, word CSV and words TextGrids, in `utts` order."""
    input:
        dataset=lambda w: TD_CFG["datasets"][w.tdsplit],
        utts=f"{W2V2_OUT}/utts/{{tdsplit}}.txt",
    output:
        directory(f"{TD}/inputs/{{tdsplit}}"),
    shell:
        "python -m word_circles.abstractography inputs {input.dataset} {input.utts} {output}"


rule td_roseg_tune:
    input:
        subspace=f"{W2V2_OUT}/roseg/subspaces/{{est}}/{{layer}}",
        train=w2v2_cache("train"),
        utts=f"{W2V2_OUT}/utts/train.txt",
        inputs=f"{TD}/inputs/train",
        evaluator=f"{TP}/evaluation",
    output:
        grid=f"{TD}/roseg/{{est}}/{{layer}}/grid.csv",
        window=f"{TD}/roseg/{{est}}/{{layer}}/window.json",
    log:
        f"{TD}/logs/roseg_tune_{{est}}_{{layer}}.log",
    params:
        cache=lambda w, input: os.path.dirname(input.train),
        grid=lambda w: "" if W2V2["tune_grid"] is None else "--grid '" + json.dumps(W2V2["tune_grid"]) + "'",
    shell:
        "python -m word_circles.graded tune-window {input.subspace} {params.cache} {input.utts} {input.inputs}/refs"
        " {input.evaluator} {output.grid} {output.window} {params.grid} --frame-offset {TD_CFG[frame_offset]} 2> {log}"


rule td_roseg_eval:
    input:
        subspaces=expand(f"{W2V2_OUT}/roseg/subspaces/{{{{est}}}}/{{layer}}", layer=W2V2["layers"]),
        windows=expand(f"{TD}/roseg/{{{{est}}}}/{{layer}}/window.json", layer=W2V2["layers"]),
        dev=w2v2_cache("devfull"),
        utts=f"{W2V2_OUT}/utts/devfull.txt",
        inputs=f"{TD}/inputs/devfull",
        evaluator=f"{TP}/evaluation",
    output:
        scores=f"{TD}/scores/roseg_{{est}}.csv",
        predictions=directory(f"{TD}/predictions/roseg_{{est}}"),
    log:
        f"{TD}/logs/roseg_eval_{{est}}.log",
    params:
        cache=lambda w, input: os.path.dirname(input.dev),
        tolerances=" ".join(map(str, TD_CFG["tolerances"])),
    shell:
        "python -m word_circles.graded evaluate {params.cache} {input.utts} {input.inputs}/refs {input.evaluator}"
        " {output.scores} {output.predictions} --subspaces {input.subspaces} --windows {input.windows}"
        " --method roseg_{wildcards.est}"
        " --tolerances {params.tolerances} --frame-offset {TD_CFG[frame_offset]} > {log} 2>&1"


rule td_roseg_graded:
    """RoSeg curves at the train-tuned W, on devfull and on TIMIT (the export abstractography reads)."""
    input:
        subspaces=expand(f"{W2V2_OUT}/roseg/subspaces/{{{{est}}}}/{{layer}}", layer=W2V2["layers"]),
        windows=expand(f"{TD}/roseg/{{{{est}}}}/{{layer}}/window.json", layer=W2V2["layers"]),
        cache=lambda w: w2v2_cache(w.gcorpus),
        utts=f"{W2V2_OUT}/utts/{{gcorpus}}.txt",
    output:
        f"{GRADED_OUT}/train-tuned/{{gcorpus}}/roseg_{{est}}_frame_graded_scores.parquet",
    wildcard_constraints:
        gcorpus="devfull|timit",
    params:
        cache=lambda w, input: os.path.dirname(input.cache),
    shell:
        "python -m word_circles.graded export {params.cache} {input.utts} {output}"
        " --subspaces {input.subspaces} --windows {input.windows}"


rule td_tune_wbc:
    """abstractography's grid search for one layer on all of train."""
    input:
        script=f"{ABST['dir']}/wb_classifier.py",
        inputs=f"{TD}/inputs/train",
        train=w2v2_cache("train"),
    output:
        json=f"{TD}/abst/{{metric_type}}/{{layer}}.json",
        grid=f"{TD}/abst/{{metric_type}}/{{layer}}.csv",
    log:
        f"{TD}/logs/tune_{{metric_type}}_{{layer}}.log",
    params:
        cache=lambda w, input: os.path.dirname(input.train),
        cmd=abst("tune-wbc"),
    shell:
        "{params.cmd} {input.inputs} {params.cache} {output.json} {output.grid} --layer {wildcards.layer}"
        " --metric-type {wildcards.metric_type} --tol {ABST[tol]} 2> {log}"


rule td_tune_rsa:
    """abstractography's 5-fold RSA F1 for one layer on all of train."""
    input:
        script=f"{ABST['dir']}/rsa_wbc.py",
        inputs=f"{TD}/inputs/train",
        train=w2v2_cache("train"),
    output:
        f"{TD}/abst/rsa/{{layer}}.json",
    log:
        f"{TD}/logs/tune_rsa_{{layer}}.log",
    params:
        cache=lambda w, input: os.path.dirname(input.train),
        cmd=abst("tune-rsa"),
    shell:
        "{params.cmd} {input.inputs} {params.cache} {output} --layer {wildcards.layer} --tol {ABST[tol]} 2> {log}"


rule td_eval_wbc:
    input:
        tune=expand(f"{TD}/abst/{{{{metric_type}}}}/{{layer}}.json", layer=W2V2["layers"]),
        inputs=f"{TD}/inputs/devfull",
        dev=w2v2_cache("devfull"),
        evaluator=f"{TP}/evaluation",
    output:
        scores=f"{TD}/scores/{{metric_type}}.csv",
        graded=f"{GRADED_OUT}/train-tuned/devfull/{{metric_type}}_frame_graded_scores.parquet",
        grid=f"{TD}/abst/{{metric_type}}/grid_search_per_layer.csv",
        predictions=directory(f"{TD}/predictions/{{metric_type}}"),
    log:
        f"{TD}/logs/eval_{{metric_type}}.log",
    params:
        cache=lambda w, input: os.path.dirname(input.dev),
        cmd=abst("eval-wbc"),
        tolerances=" ".join(map(str, TD_CFG["tolerances"])),
    shell:
        "{params.cmd} {input.inputs} {params.cache} {input.evaluator} {output.scores} {output.graded} {output.grid}"
        " --tune {input.tune} --tolerances {params.tolerances} --predictions-dir {output.predictions} > {log} 2>&1"


rule td_eval_rsa:
    input:
        tune=expand(f"{TD}/abst/rsa/{{layer}}.json", layer=W2V2["layers"]),
        train_inputs=f"{TD}/inputs/train",
        train=w2v2_cache("train"),
        inputs=f"{TD}/inputs/devfull",
        dev=w2v2_cache("devfull"),
        evaluator=f"{TP}/evaluation",
    output:
        scores=f"{TD}/scores/rsa.csv",
        graded=f"{GRADED_OUT}/train-tuned/devfull/rsa_frame_graded_scores.parquet",
        best=f"{TD}/abst/rsa/rsa_wbc_best.json",
        layers=f"{TD}/abst/rsa/rsa_wbc_layer_results.csv",
        predictions=directory(f"{TD}/predictions/rsa"),
    log:
        f"{TD}/logs/eval_rsa.log",
    params:
        train=lambda w, input: os.path.dirname(input.train),
        dev=lambda w, input: os.path.dirname(input.dev),
        cmd=abst("eval-rsa"),
        tolerances=" ".join(map(str, TD_CFG["tolerances"])),
    shell:
        "{params.cmd} {input.inputs} {params.dev} {input.evaluator} {output.scores} {output.graded} {output.best}"
        " {output.layers} --train-inputs {input.train_inputs} --train-cache {params.train} --tune {input.tune}"
        " --tolerances {params.tolerances} --predictions-dir {output.predictions} > {log} 2>&1"


rule td_xcorr:
    """graded_metrics.py's methods analysis on devfull, each method at its train-best layer."""
    input:
        inputs=f"{TD}/inputs/devfull",
        dev=w2v2_cache("devfull"),
        dissim=f"{TD}/abst/dissimilarity/grid_search_per_layer.csv",
        normtraj=f"{TD}/abst/norm_trajectory/grid_search_per_layer.csv",
        rsa_best=f"{TD}/abst/rsa/rsa_wbc_best.json",
        rsa_graded=f"{GRADED_OUT}/train-tuned/devfull/rsa_frame_graded_scores.parquet",
    output:
        f"{TD}/xcorr/graded_metrics_xcorr_summary.csv",
        f"{TD}/xcorr/graded_metrics_frame_arrays.npz",
        f"{TD}/xcorr/graded_metrics_xcorr_null.parquet",
    log:
        f"{TD}/logs/xcorr.log",
    threads: 8
    params:
        cache=lambda w, input: os.path.dirname(input.dev),
        out_dir=lambda w, output: os.path.dirname(output[0]),
        cmd=abst("xcorr"),
    shell:
        "{params.cmd} {input.inputs} {params.cache} {input.dissim} {input.normtraj} {input.rsa_best}"
        " {input.rsa_graded} {params.out_dir} --n-jobs {threads} > {log} 2>&1"


rule baselines_heldout:
    """LibriSpeech B3/B4 fit on the train utterances `baselines_b3_tune` fits on, scoring the 10% it holds out."""
    input:
        train=baseline_dataset("librispeech"),
        train_stems=baseline_train_stems("librispeech"),
        stems=baseline_stems("librispeech"),
        tune=f"{OUT}/graded-baselines-librispeech/b3_tune.json",
    output:
        phones=expand(f"{OUT}/graded-baselines-librispeech/{{model}}_heldout_phones.parquet", model=["b3", "b4"]),
        stems=f"{OUT}/graded-baselines-librispeech/heldout_stems.txt",
    params:
        out_dir=lambda w, output: os.path.dirname(output.stems),
    shell:
        "python -m word_circles.baselines held-out --corpus librispeech --train {input.train}"
        " --train-stems {input.train_stems} --eval-stems {input.stems} --tune {input.tune} {params.out_dir}"


rule td_baselines:
    """B3/B4 boundary picking tuned on held-out train (R at 20 ms), scored on devfull at every tolerance."""
    input:
        heldout=rules.baselines_heldout.output.phones,
        heldout_stems=rules.baselines_heldout.output.stems,
        dev=expand(f"{OUT}/graded-baselines-librispeech/{{model}}_phones.parquet", model=["b3", "b4"]),
        dev_stems=baseline_stems("librispeech"),
        train_inputs=f"{TD}/inputs/train",
        dev_inputs=f"{TD}/inputs/devfull",
        evaluator=f"{TP}/evaluation",
    output:
        scores=f"{TD}/scores/baselines.csv",
        refs=directory(f"{TD}/baselines/heldout_refs"),
        grids=directory(f"{TD}/baselines/boundary_eval"),
        predictions=directory(f"{TD}/predictions/baselines"),
    log:
        f"{TD}/logs/baselines.log",
    params:
        tolerances=" ".join(map(str, TD_CFG["tolerances"])),
    shell:
        "python -m word_circles.baseline_eval train-dev --heldout-phones {input.heldout}"
        " --heldout-stems {input.heldout_stems} --train-refs {input.train_inputs}/refs --dev-phones {input.dev}"
        " --dev-refs {input.dev_inputs}/refs --dev-stems {input.dev_stems} --evaluator {input.evaluator}"
        " --tolerances {params.tolerances} --heldout-refs-out {output.refs} --grid-dir {output.grids}"
        " --predictions-dir {output.predictions} {output.scores}"
        " > {log} 2>&1"


rule td_scores:
    """Every method's dev scores in one table, with each layer's train score and the layer train selects (the
    baselines have no layer and carry their own held-out train score)."""
    input:
        baselines=rules.td_baselines.output.scores,
        scores=expand(f"{TD}/scores/{{method}}.csv",
                      method=[f"roseg_{est}" for est in W2V2["estimators"]]
                      + ["dissimilarity", "norm_trajectory", "rsa"]),
        roseg=expand(f"{TD}/roseg/{{est}}/{{layer}}/window.json", est=W2V2["estimators"], layer=W2V2["layers"]),
        abst=expand(f"{TD}/abst/{{method}}/{{layer}}.json", method=["dissimilarity", "norm_trajectory", "rsa"],
                    layer=W2V2["layers"]),
    output:
        f"{TD}/dev_scores.csv",
    run:
        import pandas as pd

        train = []
        for path in input.roseg:
            window = json.loads(open(path).read())
            est = os.path.basename(os.path.dirname(os.path.dirname(path)))
            train.append({"method": f"roseg_{est}", "layer": window["layer"], "train_objective": "R@20ms",
                          "train_score": window["selected"]["R"]})
        for path in input.abst:
            tuned = json.loads(open(path).read())
            train.append({"method": os.path.basename(os.path.dirname(path)), "layer": tuned["layer"],
                          "train_objective": f"F1@{tuned['tolerance'] * 1000:g}ms", "train_score": tuned["f1"]})
        train = pd.DataFrame(train)
        train["train_selected"] = train["train_score"] == train.groupby("method")["train_score"].transform("max")
        dev = pd.concat([pd.read_csv(p) for p in input.scores], ignore_index=True)
        dev = pd.concat([dev.merge(train, on=["method", "layer"], how="left"), pd.read_csv(input.baselines)],
                        ignore_index=True)
        dev["layer"] = dev["layer"].astype("Int64")
        dev.insert(dev.columns.get_loc("tolerance") + 1, "tolerance_ms",
                   [t * 20 if float(t).is_integer() else t * 1000 for t in dev["tolerance"]])
        dev.to_csv(output[0], index=False)


rule train_dev:
    input:
        f"{TD}/dev_scores.csv",
        f"{TD}/xcorr/graded_metrics_xcorr_summary.csv",
        expand(f"{GRADED_OUT}/train-tuned/{{gcorpus}}/roseg_{{est}}_frame_graded_scores.parquet",
               gcorpus=["devfull", "timit"], est=W2V2["estimators"]),
