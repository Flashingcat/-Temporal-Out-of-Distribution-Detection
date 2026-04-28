# Schirrmeister2017 Experiment

Assumptions:
- MOABB predefined split is used: train run (0train) and test run (1test).
- Left hand and right hand are treated as ID classes.
- Feet is treated as OOD class.
- Rest is excluded from training and evaluation.
- Stable MI interval is defined as cue onset + 0.0 s to cue onset + 4.0 s.
- Window length = 2.0 s, stride = 31 samples (~0.124 s).

## Macro Average

backbone      method  task_acc  id_cls_acc  id_vs_ood_auroc   id_fpr  event_precision  event_recall  event_f1  mean_latency_sec  fa_per_min   tau
  eegnet        DICE  0.866765    0.945175         0.598580 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet     Dropout  0.866765    0.951858         0.637616 0.038251         0.245129      0.046429  0.069298          3.145992         NaN 0.135
  eegnet         EBO  0.866765    0.949485         0.635229 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet   G-OpenMax  0.866765    0.950606         0.606783 0.122377         0.277797      0.208929  0.217813          2.642449         NaN 0.135
  eegnet        GRAM  0.866765    0.949485         0.531556 0.222270         0.326776      0.323214  0.315614          2.864395         NaN 0.135
  eegnet    GradNorm  0.866765    0.949485         0.608387 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet         MSP  0.866765    0.949485         0.621263 0.037144         0.184066      0.035714  0.053991          3.337810         NaN 0.135
  eegnet    MaxLogit  0.866765    0.949485         0.635187 0.000222         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet        ODIN  0.866765    0.949485         0.641251 0.575894         0.331938      0.771429  0.458719          2.605037         NaN 0.135
  eegnet     OpenMax  0.866765    0.949650         0.625607 0.539665         0.358521      0.758929  0.474172          2.617515         NaN 0.135
  eegnet       ReAct  0.866765    0.948877         0.633186 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet TempScaling  0.866765    0.949485         0.629755 0.050790         0.216982      0.075000  0.105213          3.247854         NaN 0.135
  eegnet         VIM  0.866765    0.949485         0.545852 0.507706         0.299892      0.430357  0.346183          2.940288         NaN 0.135

## Output Files

- `results/schirrmeister2017_subject_results.csv`
- `results/schirrmeister2017_summary.csv`
- `results/schirrmeister2017_details.json`