# Rest vs Task Benchmark

                method  accuracy  balanced_accuracy  precision   recall       f1  decode_time_sec_per_window  decode_windows_per_sec
                eegnet  0.729019           0.734207   0.687393 0.808131 0.731775                    0.000542             1854.567736
        shallowconvnet  0.729869           0.725852   0.744988 0.697428 0.704480                    0.000431             2344.618211
hybrid_fast_csp_logreg  0.686707           0.687422   0.655160 0.793604 0.704289                    0.001531              654.323896
          swpc_csp_lda  0.662654           0.660762   0.642937 0.735641 0.665236                    0.000263             3822.698220
       fbcsp_mibif_lda  0.660905           0.656366   0.649524 0.635361 0.634655                    0.001336              751.814286
 fast_bandpower_logreg  0.644051           0.644464   0.643094 0.617765 0.577338                    0.001331              753.572693
    fast_bandpower_svm  0.643607           0.644108   0.639121 0.623200 0.579178                    0.001322              757.604269
    fast_bandpower_lda  0.632830           0.629840   0.673019 0.550668 0.540828                    0.001304              767.718825
