# Weibo2014 Experiment

Assumptions:
- Odd/even trials are split into train/test within each subject.
- Left hand and right hand are treated as ID classes.
- Feet is treated as the OOD motor imagery class.
- Other classes (hands, mixed limbs, rest) are ignored for training/evaluation.
- Stable MI interval is defined as cue onset + 3.0 s to cue onset + 7.0 s.
- Window length = 2.0 s, stride = 25 samples (~0.125 s).

## Macro Average

backbone          method  task_acc  id_cls_acc  id_vs_ood_auroc   id_fpr  event_precision  event_recall  event_f1  mean_latency_sec  fa_per_min   tau
  eegnet            DICE  0.946888    0.514090         0.582065 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet             EBO  0.946888    0.629465         0.606661 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet       G-OpenMax  0.946888    0.610440         0.572106 0.311512         0.396045      0.436114  0.403335          2.869897         NaN 0.135
  eegnet            GRAM  0.946888    0.629465         0.501747 0.495742         0.366449      0.618022  0.458139          2.894041         NaN 0.135
  eegnet        GradNorm  0.946888    0.629465         0.623412 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet             MSP  0.946888    0.629465         0.591797 0.447100         0.421453      0.715871  0.511304          2.836412         NaN 0.135
  eegnet        MaxLogit  0.946888    0.629465         0.606798 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet            ODIN  0.946888    0.629465         0.616475 0.995037         0.358086      0.996875  0.526604          2.435619         NaN 0.135
  eegnet         OpenMax  0.946888    0.630574         0.447939 0.998621         0.357349      0.993750  0.525372          2.435323         NaN 0.135
  eegnet           ReAct  0.946888    0.627444         0.597437 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet            Temp  0.946888    0.629465         0.546602 0.558779         0.365415      0.704261  0.476542          2.713020         NaN 0.135
  eegnet        TempDens  0.946888    0.629465         0.499367 0.588503         0.354452      0.665395  0.459866          2.675931         NaN 0.135
  eegnet        TempGRAM  0.946888    0.629465         0.536759 0.622460         0.374692      0.780210  0.503847          2.681522         NaN 0.135
  eegnet     TempScaling  0.946888    0.629465         0.592012 0.425799         0.426475      0.668187  0.504412          2.873110         NaN 0.135
  eegnet             VIM  0.946888    0.629465         0.529841 0.498741         0.394363      0.349130  0.359423          3.154409         NaN 0.135
  eegnet        aug+DICE  0.946888    0.517535         0.583038 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet         aug+EBO  0.946888    0.627611         0.604278 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet   aug+G-OpenMax  0.946888    0.610350         0.570478 0.329925         0.397292      0.482858  0.427171          2.831513         NaN 0.135
  eegnet        aug+GRAM  0.946888    0.627611         0.558184 0.788099         0.374003      0.872730  0.519861          2.728142         NaN 0.135
  eegnet    aug+GradNorm  0.946888    0.627611         0.621635 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet         aug+MSP  0.946888    0.627611         0.590762 0.459254         0.407981      0.704963  0.500676          2.811924         NaN 0.135
  eegnet    aug+MaxLogit  0.946888    0.627611         0.604808 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet        aug+ODIN  0.946888    0.631049         0.616126 0.996415         0.356975      0.993750  0.524965          2.435323         NaN 0.135
  eegnet     aug+OpenMax  0.946888    0.628536         0.445935 0.998343         0.357349      0.993750  0.525372          2.435323         NaN 0.135
  eegnet       aug+ReAct  0.946888    0.627223         0.594669 0.000000         0.000000      0.000000  0.000000               NaN         NaN 0.135
  eegnet    aug+TempDens  0.946888    0.627611         0.500731 0.501074         0.350560      0.544611  0.419407          2.736159         NaN 0.135
  eegnet aug+TempScaling  0.946888    0.627611         0.590830 0.433929         0.411333      0.668666  0.495309          2.842674         NaN 0.135
  eegnet         aug+VIM  0.946888    0.627611         0.533578 0.415788         0.370681      0.214384  0.264514          3.113641         NaN 0.135

## Output Files

- `results/weibo2014_subject_results.csv`
- `results/weibo2014_summary.csv`
- `results/weibo2014_details.json`