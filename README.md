# BNCI2014001 Initial Experiment

Assumptions:
- Session 1 uses runs 0-1 plus labeled runs 3-6 for training, run 2 plus labeled runs 7-8 for validation.
- Session 2 is the test session.
- Stable MI interval is defined as cue onset + 0.5 s to cue onset + 4.0 s.
- Window length = 2.0 s, stride = 31 samples (~0.124 s).
- Physical GPU 1 was selected via CUDA_VISIBLE_DEVICES=1. Inside PyTorch it is exposed as cuda:0.

## Macro Average

backbone          method  task_acc  id_cls_acc  id_vs_ood_auroc   id_fpr  event_precision  event_recall  event_f1  mean_latency_sec  fa_per_min   tau
  eegnet            DICE  0.807546    0.712539         0.375441 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet             EBO  0.807546    0.738753         0.501290 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet       G-OpenMax  0.807546    0.738571         0.538813 0.324887         0.380885      0.297562  0.326698          2.921628         NaN 0.135
  eegnet            GRAM  0.807546    0.738753         0.646164 0.524910         0.510629      0.692604  0.583355          2.633522         NaN 0.135
  eegnet        GradNorm  0.807546    0.738753         0.419807 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet             MSP  0.807546    0.738753         0.503417 0.258623         0.378794      0.247005  0.284665          3.032918         NaN 0.135
  eegnet        MaxLogit  0.807546    0.738753         0.501636 0.000725         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet            ODIN  0.807546    0.738753         0.496526 0.955767         0.473058      0.855904  0.608732          2.330839         NaN 0.135
  eegnet         OpenMax  0.807546    0.738700         0.509761 0.859946         0.464072      0.813394  0.589265          2.357253         NaN 0.135
  eegnet           ReAct  0.807546    0.740151         0.536857 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet            Temp  0.807546    0.738753         0.643268 0.580862         0.492246      0.739334  0.585919          2.568123         NaN 0.135
  eegnet        TempDens  0.807546    0.738753         0.698914 0.567014         0.526610      0.773893  0.621881          2.553560         NaN 0.135
  eegnet        TempGRAM  0.807546    0.738753         0.679762 0.683301         0.493965      0.806382  0.609514          2.466864         NaN 0.135
  eegnet     TempScaling  0.807546    0.738753         0.503368 0.238181         0.357869      0.212845  0.247831          3.040306         NaN 0.135
  eegnet             VIM  0.807546    0.738753         0.559252 0.582952         0.452279      0.523553  0.477805          2.922913         NaN 0.135
  eegnet        aug+DICE  0.807546    0.711735         0.374077 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet         aug+EBO  0.807546    0.741184         0.501509 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet   aug+G-OpenMax  0.807546    0.737581         0.535289 0.332825         0.387097      0.315033  0.340326          2.960483         NaN 0.135
  eegnet        aug+GRAM  0.807546    0.741184         0.463215 0.880150         0.442259      0.794484  0.565932          2.450581         NaN 0.135
  eegnet    aug+GradNorm  0.807546    0.741184         0.423925 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet         aug+MSP  0.807546    0.741184         0.503726 0.264615         0.375030      0.254293  0.289208          3.030208         NaN 0.135
  eegnet    aug+MaxLogit  0.807546    0.741184         0.501896 0.000360         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet        aug+ODIN  0.807546    0.739568         0.494617 0.960020         0.474898      0.860800  0.611528          2.328882         NaN 0.135
  eegnet     aug+OpenMax  0.807546    0.741137         0.501821 0.867286         0.463848      0.810553  0.588359          2.355459         NaN 0.135
  eegnet       aug+ReAct  0.807546    0.741948         0.534174 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet aug+TempScaling  0.807546    0.741184         0.503670 0.242908         0.345554      0.215035  0.246364          3.064069         NaN 0.135
  eegnet         aug+VIM  0.807546    0.741184         0.557706 0.517298         0.453955      0.419953  0.425738          2.957494         NaN 0.135

## Output Files

- `results/bnci2014001_subject_results.csv`
- `results/bnci2014001_summary.csv`
- `results/bnci2014001_details.json`