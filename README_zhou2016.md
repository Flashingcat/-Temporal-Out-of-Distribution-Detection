# Zhou2016 Experiment

Assumptions:
- Sessions 0 and 1 are used for training.
- Session 2 is used for testing.
- Left hand and right hand are treated as ID classes.
- Feet is treated as the OOD motor imagery class.
- Stable MI interval is defined as cue onset + 1.0 s to cue onset + 5.0 s.
- Window length = 2.0 s, stride = 31 samples (~0.124 s).

## Macro Average

backbone          method  task_acc  id_cls_acc  id_vs_ood_auroc   id_fpr  event_precision  event_recall  event_f1  mean_latency_sec  fa_per_min   tau
  eegnet            DICE  0.797537    0.842358         0.242580 0.000000         0.000000         0.000  0.000000               NaN         NaN 0.135
  eegnet             EBO  0.797537    0.855983         0.537575 0.000000         0.000000         0.000  0.000000               NaN         NaN 0.135
  eegnet       G-OpenMax  0.797537    0.850096         0.664404 0.342940         0.279742         0.770  0.408711          3.127662         NaN 0.135
  eegnet            GRAM  0.797537    0.855983         0.669437 0.312421         0.301763         0.745  0.429045          2.741962         NaN 0.135
  eegnet        GradNorm  0.797537    0.855983         0.335627 0.000000         0.000000         0.000  0.000000               NaN         NaN 0.135
  eegnet             MSP  0.797537    0.855983         0.560944 0.205559         0.221057         0.345  0.264062          3.544710         NaN 0.135
  eegnet        MaxLogit  0.797537    0.855983         0.543635 0.000103         0.000000         0.000  0.000000               NaN         NaN 0.135
  eegnet            ODIN  0.797537    0.855983         0.551088 0.931477         0.299932         0.975  0.458579          2.060340         NaN 0.135
  eegnet         OpenMax  0.797537    0.855983         0.539573 0.929236         0.297613         0.965  0.454796          1.975336         NaN 0.135
  eegnet           ReAct  0.797537    0.856809         0.644127 0.000000         0.000000         0.000  0.000000               NaN         NaN 0.135
  eegnet            Temp  0.797537    0.855983         0.839340 0.436037         0.308004         0.950  0.465015          2.336027         NaN 0.135
  eegnet        TempDens  0.797537    0.855983         0.857368 0.393498         0.333940         0.955  0.494771          2.262408         NaN 0.135
  eegnet        TempGRAM  0.797537    0.855983         0.791566 0.543202         0.298659         0.965  0.455966          2.233115         NaN 0.135
  eegnet     TempScaling  0.797537    0.855983         0.560129 0.218811         0.208326         0.345  0.242686          3.448693         NaN 0.135
  eegnet             VIM  0.797537    0.855983         0.606013 0.481476         0.271008         0.670  0.385445          3.290073         NaN 0.135
  eegnet        aug+DICE  0.797537    0.841532         0.241496 0.000000         0.000000         0.000  0.000000               NaN         NaN 0.135
  eegnet         aug+EBO  0.797537    0.856189         0.536167 0.000000         0.000000         0.000  0.000000               NaN         NaN 0.135
  eegnet   aug+G-OpenMax  0.797537    0.848445         0.675467 0.353160         0.282243         0.780  0.413005          3.056222         NaN 0.135
  eegnet        aug+GRAM  0.797537    0.856189         0.402395 0.703745         0.236806         0.740  0.357180          2.875248         NaN 0.135
  eegnet    aug+GradNorm  0.797537    0.856189         0.339162 0.000000         0.000000         0.000  0.000000               NaN         NaN 0.135
  eegnet         aug+MSP  0.797537    0.856189         0.560142 0.211237         0.207972         0.325  0.248761          3.505208         NaN 0.135
  eegnet    aug+MaxLogit  0.797537    0.856189         0.542659 0.000103         0.000000         0.000  0.000000               NaN         NaN 0.135
  eegnet        aug+ODIN  0.797537    0.856190         0.547539 0.937669         0.298991         0.975  0.457477          2.045784         NaN 0.135
  eegnet     aug+OpenMax  0.797537    0.856189         0.533592 0.933058         0.300039         0.970  0.458192          1.977440         NaN 0.135
  eegnet       aug+ReAct  0.797537    0.856292         0.638191 0.000000         0.000000         0.000  0.000000               NaN         NaN 0.135
  eegnet    aug+TempDens  0.797537    0.856189         0.852412 0.200894         0.415078         0.870  0.560964          2.477976         NaN 0.135
  eegnet aug+TempScaling  0.797537    0.856189         0.559390 0.226143         0.220954         0.345  0.250552          3.450725         NaN 0.135
  eegnet         aug+VIM  0.797537    0.856189         0.606700 0.412718         0.275497         0.585  0.374015          3.442930         NaN 0.135

## Output Files

- `results/zhou2016_subject_results.csv`
- `results/zhou2016_summary.csv`
- `results/zhou2016_details.json`