# cuBLASLt NVFP4 GEMM Sample

## 2048x2048x2048

<details>
<summary>10 runs</summary>

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 156.548 ms (3 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 134 J (avg 856.7 W over window)
SM Clock: avg 1965.0 MHz sd 0.0 MHz min 1965 MHz max 1965 MHz
Power: avg 234.6 W min 221.179 W max 261.404 W
Temp: avg 38.0 C min 38 C max 38 C
Throttle: none

Trace (3 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.200     1965     221.2       38          none   |================================|
      51.991     1965     221.2       38          none   |================================|
     102.963     1965     261.4       38          none   |================================|
Average Runtime: 6.46929 us
Average Throughput: 2655.61 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 154.340 ms (3 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 130 J (avg 846.5 W over window)
SM Clock: avg 1965.0 MHz sd 0.0 MHz min 1965 MHz max 1965 MHz
Power: avg 217.9 W min 205.474 W max 242.79 W
Temp: avg 25.0 C min 25 C max 25 C
Throttle: none

Trace (3 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.141     1965     205.5       25          none   |================================|
      51.888     1965     205.5       25          none   |================================|
     103.688     1965     242.8       25          none   |================================|
Average Runtime: 6.4483 us
Average Throughput: 2664.25 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 156.994 ms (3 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 137 J (avg 878.1 W over window)
SM Clock: avg 1965.0 MHz sd 0.0 MHz min 1965 MHz max 1965 MHz
Power: avg 243.6 W min 222.004 W max 286.919 W
Temp: avg 27.0 C min 27 C max 27 C
Throttle: none

Trace (3 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.151     1965     222.0       27          none   |================================|
      55.137     1965     222.0       27          none   |================================|
     106.151     1965     286.9       27          none   |================================|
Average Runtime: 6.45649 us
Average Throughput: 2660.87 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 154.777 ms (3 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 67 J (avg 436.9 W over window)
SM Clock: avg 1965.0 MHz sd 0.0 MHz min 1965 MHz max 1965 MHz
Power: avg 237.5 W min 220.985 W max 245.724 W
Temp: avg 29.0 C min 29 C max 29 C
Throttle: none

Trace (3 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.263     1965     221.0       29          none   |================================|
      53.070     1965     245.7       29          none   |================================|
     104.127     1965     245.7       29          none   |================================|
Average Runtime: 6.48465 us
Average Throughput: 2649.31 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 153.320 ms (3 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 132 J (avg 862.3 W over window)
SM Clock: avg 1965.0 MHz sd 0.0 MHz min 1965 MHz max 1965 MHz
Power: avg 211.2 W min 207.94 W max 212.793 W
Temp: avg 26.0 C min 26 C max 26 C
Throttle: none

Trace (3 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.169     1965     207.9       26          none   |================================|
      51.825     1965     212.8       26          none   |================================|
     102.709     1965     212.8       26          none   |================================|
Average Runtime: 6.45547 us
Average Throughput: 2661.29 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 156.342 ms (3 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 128 J (avg 823.8 W over window)
SM Clock: avg 1965.0 MHz sd 0.0 MHz min 1965 MHz max 1965 MHz
Power: avg 253.4 W min 228.455 W max 303.216 W
Temp: avg 30.7 C min 28 C max 36 C
Throttle: none

Trace (3 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.246     1965     228.5       28          none   |================================|
      54.706     1965     228.5       28          none   |================================|
     105.653     1965     303.2       36          none   |================================|
Average Runtime: 6.40136 us
Average Throughput: 2683.78 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 154.177 ms (3 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 134 J (avg 873.0 W over window)
SM Clock: avg 1965.0 MHz sd 0.0 MHz min 1965 MHz max 1965 MHz
Power: avg 238.7 W min 220.02 W max 276.12 W
Temp: avg 31.3 C min 29 C max 36 C
Throttle: none

Trace (3 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.226     1965     220.0       29          none   |================================|
      52.476     1965     220.0       29          none   |================================|
     103.263     1965     276.1       36          none   |================================|
Average Runtime: 6.40665 us
Average Throughput: 2681.57 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 153.249 ms (3 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 127 J (avg 832.0 W over window)
SM Clock: avg 1965.0 MHz sd 0.0 MHz min 1965 MHz max 1965 MHz
Power: avg 256.5 W min 241.304 W max 264.166 W
Temp: avg 41.0 C min 41 C max 41 C
Throttle: none

Trace (3 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.232     1965     241.3       41          none   |================================|
      51.754     1965     264.2       41          none   |================================|
     102.631     1965     264.2       41          none   |================================|
Average Runtime: 6.45769 us
Average Throughput: 2660.38 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 156.354 ms (3 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 133 J (avg 856.1 W over window)
SM Clock: avg 1965.0 MHz sd 0.0 MHz min 1965 MHz max 1965 MHz
Power: avg 244.8 W min 220.945 W max 292.486 W
Temp: avg 30.0 C min 28 C max 34 C
Throttle: none

Trace (3 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.247     1965     220.9       28          none   |================================|
      54.746     1965     220.9       28          none   |================================|
     105.628     1965     292.5       34          none   |================================|
Average Runtime: 6.46277 us
Average Throughput: 2658.28 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 154.261 ms (3 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 114 J (avg 744.7 W over window)
SM Clock: avg 1965.0 MHz sd 0.0 MHz min 1965 MHz max 1965 MHz
Power: avg 234.2 W min 220.683 W max 240.977 W
Temp: avg 27.0 C min 27 C max 27 C
Throttle: none

Trace (3 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.311     1965     220.7       27          none   |================================|
      52.562     1965     241.0       27          none   |================================|
     103.362     1965     241.0       27          none   |================================|
Average Runtime: 6.48977 us
Average Throughput: 2647.22 TFLOP/s
```

</details>

## 4096x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 610.450 ms (12 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 588 J (avg 964.3 W over window)
SM Clock: avg 1604.7 MHz sd 211.5 MHz min 1417 MHz max 1965 MHz
Power: avg 438.3 W min 253.291 W max 640.688 W
Temp: avg 46.2 C min 39 C max 51 C
Throttle: SwPowerCap

Trace (12 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.151     1965     253.4       39          none   |================================|
      51.667     1965     253.3       39          none   |================================|
     102.379     1965     253.3       39          none   |================================|
     153.299     1575     339.0       45    SwPowerCap   |==========================      |
     204.045     1492     339.0       45    SwPowerCap   |========================        |
     254.952     1492     418.9       48    SwPowerCap   |========================        |
     305.693     1492     494.1       48    SwPowerCap   |========================        |
     356.690     1492     494.1       49    SwPowerCap   |========================        |
     407.403     1492     566.7       50    SwPowerCap   |========================        |
     458.331     1492     566.7       50    SwPowerCap   |========================        |
     509.065     1417     640.7       51    SwPowerCap   |=======================         |
     560.021     1417     640.7       51    SwPowerCap   |=======================         |
Average Runtime: 33.0694 us
Average Throughput: 4156.07 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 610.770 ms (12 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 590 J (avg 967.0 W over window)
SM Clock: avg 1628.0 MHz sd 195.9 MHz min 1447 MHz max 1965 MHz
Power: avg 431.1 W min 240.984 W max 662.19 W
Temp: avg 33.8 C min 26 C max 39 C
Throttle: SwPowerCap

Trace (12 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.116     1965     241.0       26          none   |================================|
      51.314     1965     272.1       26          none   |================================|
     102.208     1965     272.1       26          none   |================================|
     153.131     1507     355.5       34    SwPowerCap   |=========================       |
     204.016     1507     355.5       34    SwPowerCap   |=========================       |
     254.940     1530     421.8       35    SwPowerCap   |=========================       |
     305.722     1530     421.8       35    SwPowerCap   |=========================       |
     356.585     1530     511.3       37    SwPowerCap   |=========================       |
     407.407     1530     511.3       37    SwPowerCap   |=========================       |
     458.328     1530     574.1       38    SwPowerCap   |=========================       |
     509.209     1530     574.1       38    SwPowerCap   |=========================       |
     560.166     1447     662.2       39    SwPowerCap   |========================        |
Average Runtime: 32.269 us
Average Throughput: 4259.17 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 618.726 ms (12 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 586 J (avg 947.5 W over window)
SM Clock: avg 1613.5 MHz sd 194.0 MHz min 1387 MHz max 1965 MHz
Power: avg 438.5 W min 247.753 W max 631.064 W
Temp: avg 34.3 C min 27 C max 40 C
Throttle: SwPowerCap

Trace (12 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.117     1965     247.8       27          none   |================================|
      51.907     1965     247.8       27          none   |================================|
     102.885     1770     324.0       27    SwPowerCap   |=============================   |
     153.816     1770     324.0       27    SwPowerCap   |=============================   |
     204.737     1522     388.8       36    SwPowerCap   |=========================       |
     255.660     1522     388.8       36    SwPowerCap   |=========================       |
     306.508     1515     479.2       37    SwPowerCap   |=========================       |
     357.398     1515     479.2       37    SwPowerCap   |=========================       |
     409.396     1522     559.9       39    SwPowerCap   |=========================       |
     466.338     1522     559.9       39    SwPowerCap   |=========================       |
     517.282     1387     631.1       40    SwPowerCap   |=======================         |
     568.125     1387     631.1       40    SwPowerCap   |=======================         |
Average Runtime: 33.0503 us
Average Throughput: 4158.48 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 561.386 ms (11 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 507 J (avg 903.1 W over window)
SM Clock: avg 1658.7 MHz sd 153.2 MHz min 1545 MHz max 1965 MHz
Power: avg 405.4 W min 249.432 W max 603.385 W
Temp: avg 35.9 C min 29 C max 42 C
Throttle: SwPowerCap

Trace (11 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.148     1965     249.4       29          none   |================================|
      51.899     1965     249.4       29          none   |================================|
     102.609     1695     292.9       29          none   |============================    |
     153.495     1695     292.9       29          none   |============================    |
     204.197     1545     373.9       38    SwPowerCap   |=========================       |
     255.116     1545     373.9       38    SwPowerCap   |=========================       |
     305.807     1582     447.6       39    SwPowerCap   |==========================      |
     356.843     1567     447.6       39    SwPowerCap   |==========================      |
     407.557     1567     525.2       41    SwPowerCap   |==========================      |
     459.588     1560     603.4       42    SwPowerCap   |=========================       |
     510.324     1560     603.4       42    SwPowerCap   |=========================       |
Average Runtime: 31.3366 us
Average Throughput: 4385.89 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 622.872 ms (12 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 582 J (avg 934.8 W over window)
SM Clock: avg 1605.4 MHz sd 210.1 MHz min 1425 MHz max 1965 MHz
Power: avg 443.4 W min 246.552 W max 668.557 W
Temp: avg 34.5 C min 26 C max 39 C
Throttle: SwPowerCap

Trace (12 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.110     1965     246.6       27          none   |================================|
      63.011     1965     285.3       26          none   |================================|
     113.947     1965     285.3       26          none   |================================|
     164.862     1492     364.3       35    SwPowerCap   |========================        |
     215.687     1492     364.3       35    SwPowerCap   |========================        |
     266.539     1515     442.3       36    SwPowerCap   |=========================       |
     317.387     1515     442.3       36    SwPowerCap   |=========================       |
     369.257     1522     520.8       38    SwPowerCap   |=========================       |
     419.947     1522     520.8       38    SwPowerCap   |=========================       |
     470.873     1425     590.4       39    SwPowerCap   |=======================         |
     521.650     1425     590.4       39    SwPowerCap   |=======================         |
     572.571     1462     668.6       39    SwPowerCap   |========================        |
Average Runtime: 32.8421 us
Average Throughput: 4184.84 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 611.088 ms (12 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 563 J (avg 922.5 W over window)
SM Clock: avg 1619.9 MHz sd 200.2 MHz min 1440 MHz max 1965 MHz
Power: avg 433.1 W min 252.411 W max 656.061 W
Temp: avg 36.5 C min 29 C max 41 C
Throttle: SwPowerCap

Trace (12 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.132     1965     252.4       29          none   |================================|
      51.913     1965     267.6       29          none   |================================|
     102.703     1965     267.6       29          none   |================================|
     153.604     1515     354.1       37    SwPowerCap   |=========================       |
     204.370     1515     354.1       37    SwPowerCap   |=========================       |
     255.320     1507     430.7       37    SwPowerCap   |=========================       |
     306.063     1507     430.7       37    SwPowerCap   |=========================       |
     357.014     1515     508.0       40    SwPowerCap   |=========================       |
     407.763     1515     508.0       40    SwPowerCap   |=========================       |
     458.765     1515     584.1       41    SwPowerCap   |=========================       |
     509.542     1515     584.1       41    SwPowerCap   |=========================       |
     560.607     1440     656.1       41    SwPowerCap   |=======================         |
Average Runtime: 32.6578 us
Average Throughput: 4208.46 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 610.450 ms (12 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 556 J (avg 910.9 W over window)
SM Clock: avg 1653.7 MHz sd 220.2 MHz min 1492 MHz max 1965 MHz
Power: avg 423.8 W min 245.401 W max 613.144 W
Temp: avg 36.5 C min 29 C max 42 C
Throttle: SwPowerCap

Trace (12 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.131     1965     245.4       29          none   |================================|
      51.701     1965     245.4       29          none   |================================|
     102.535     1965     304.7       29          none   |================================|
     153.325     1965     304.7       29          none   |================================|
     204.121     1500     382.2       38    SwPowerCap   |========================        |
     254.947     1500     382.2       38    SwPowerCap   |========================        |
     305.720     1500     458.4       39    SwPowerCap   |========================        |
     356.577     1500     458.4       39    SwPowerCap   |========================        |
     407.388     1500     538.8       42    SwPowerCap   |========================        |
     458.157     1500     538.8       42    SwPowerCap   |========================        |
     508.985     1492     613.1       42    SwPowerCap   |========================        |
     559.824     1492     613.1       42    SwPowerCap   |========================        |
Average Runtime: 32.2181 us
Average Throughput: 4265.89 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 610.677 ms (12 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 565 J (avg 925.9 W over window)
SM Clock: avg 1642.3 MHz sd 228.3 MHz min 1470 MHz max 1965 MHz
Power: avg 439.2 W min 267.085 W max 625.146 W
Temp: avg 49.3 C min 42 C max 54 C
Throttle: SwPowerCap

Trace (12 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.140     1965     267.1       42          none   |================================|
      51.659     1965     267.1       42          none   |================================|
     102.395     1965     317.2       44          none   |================================|
     153.376     1965     317.2       44          none   |================================|
     204.108     1470     401.4       51    SwPowerCap   |========================        |
     255.012     1470     401.4       51    SwPowerCap   |========================        |
     305.883     1485     473.4       52    SwPowerCap   |========================        |
     356.811     1485     473.4       52    SwPowerCap   |========================        |
     407.546     1477     550.8       53    SwPowerCap   |========================        |
     458.486     1477     550.8       53    SwPowerCap   |========================        |
     509.243     1492     625.1       54    SwPowerCap   |========================        |
     560.165     1492     625.1       54    SwPowerCap   |========================        |
Average Runtime: 33.1433 us
Average Throughput: 4146.81 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 613.181 ms (12 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 590 J (avg 963.1 W over window)
SM Clock: avg 1612.9 MHz sd 205.7 MHz min 1432 MHz max 1965 MHz
Power: avg 439.7 W min 251.322 W max 665.753 W
Temp: avg 37.3 C min 29 C max 41 C
Throttle: SwPowerCap

Trace (12 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.117     1965     251.3       29          none   |================================|
      51.535     1965     251.3       29          none   |================================|
     102.538     1965     299.4       36          none   |================================|
     153.256     1507     299.4       36          none   |=========================       |
     204.250     1507     381.1       37    SwPowerCap   |=========================       |
     255.023     1515     381.1       37    SwPowerCap   |=========================       |
     308.064     1515     456.1       39    SwPowerCap   |=========================       |
     358.702     1537     535.5       41    SwPowerCap   |=========================       |
     409.591     1537     535.5       41    SwPowerCap   |=========================       |
     460.184     1455     609.6       41    SwPowerCap   |========================        |
     510.994     1455     609.6       41    SwPowerCap   |========================        |
     561.615     1432     665.8       41    SwPowerCap   |=======================         |
Average Runtime: 32.9979 us
Average Throughput: 4165.08 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 37, cluster shape 6, split-k 1
Window: 560.721 ms (11 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 503 J (avg 898.3 W over window)
SM Clock: avg 1681.0 MHz sd 174.0 MHz min 1567 MHz max 1965 MHz
Power: avg 396.7 W min 248.18 W max 568.363 W
Temp: avg 35.5 C min 28 C max 40 C
Throttle: SwPowerCap

Trace (11 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.147     1965     248.3       28          none   |================================|
      51.851     1965     248.2       28          none   |================================|
     102.727     1965     248.2       28          none   |================================|
     153.583     1582     333.6       36    SwPowerCap   |==========================      |
     204.350     1582     333.6       36    SwPowerCap   |==========================      |
     255.250     1582     416.1       38    SwPowerCap   |==========================      |
     306.109     1582     416.1       38    SwPowerCap   |==========================      |
     357.057     1567     491.2       39    SwPowerCap   |==========================      |
     407.974     1567     491.2       39    SwPowerCap   |==========================      |
     458.858     1567     568.4       40    SwPowerCap   |==========================      |
     509.773     1567     568.4       40    SwPowerCap   |==========================      |
Average Runtime: 31.4071 us
Average Throughput: 4376.05 TFLOP/s
```

</details>

## 8192x8192x8192

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3937.123 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3906 J (avg 992.2 W over window)
SM Clock: avg 1252.8 MHz sd 127.2 MHz min 1117 MHz max 1965 MHz
Power: avg 881.9 W min 254.775 W max 1001.27 W
Temp: avg 54.0 C min 39 C max 56 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.174     1965     254.8       39          none   |================================|
      51.569     1965     254.8       39          none   |================================|
     102.464     1492     310.8       39          none   |========================        |
     153.202     1492     310.8       39          none   |========================        |
     203.913     1117     397.2       50    SwPowerCap   |==================              |
     254.773     1117     397.2       50    SwPowerCap   |==================              |
     305.555     1267     473.2       50    SwPowerCap   |=====================           |
     356.523     1267     473.2       50    SwPowerCap   |=====================           |
     407.294     1237     539.2       52    SwPowerCap   |====================            |
     458.090     1237     539.2       52    SwPowerCap   |====================            |
     508.901     1237     623.3       52    SwPowerCap   |====================            |
     559.677     1237     623.3       52    SwPowerCap   |====================            |
     610.556     1170     684.0       53    SwPowerCap   |===================             |
     661.271     1170     684.0       53    SwPowerCap   |===================             |
     712.235     1177     768.1       53    SwPowerCap   |===================             |
     762.961     1177     768.1       53    SwPowerCap   |===================             |
     813.912     1170     838.2       53    SwPowerCap   |===================             |
     864.690     1170     838.2       53    SwPowerCap   |===================             |
     915.622     1177     910.2       54    SwPowerCap   |===================             |
     967.345     1177     910.2       54    SwPowerCap   |===================             |
    1018.303     1185     969.3       54    SwPowerCap   |===================             |
    1070.068     1185     969.3       54    SwPowerCap   |===================             |
    1120.788     1200    1001.3       54    SwPowerCap   |====================            |
    1171.506     1200    1001.3       54    SwPowerCap   |====================            |
    1222.226     1207     996.9       55    SwPowerCap   |====================            |
    1272.868     1207     996.9       55    SwPowerCap   |====================            |
    1323.718     1237     992.9       55    SwPowerCap   |====================            |
    1374.438     1237     992.9       55    SwPowerCap   |====================            |
    1425.313     1245     988.8       55    SwPowerCap   |====================            |
    1476.039     1237     988.8       55    SwPowerCap   |====================            |
    1526.786     1237     985.1       55    SwPowerCap   |====================            |
    1577.402     1237     985.1       55    SwPowerCap   |====================            |
    1630.192     1237     987.1       55    SwPowerCap   |====================            |
    1680.772     1237     987.6       55    SwPowerCap   |====================            |
    1731.621     1237     987.6       55    SwPowerCap   |====================            |
    1782.343     1237     988.9       55    SwPowerCap   |====================            |
    1833.181     1237     988.9       55    SwPowerCap   |====================            |
    1883.925     1245     988.6       55    SwPowerCap   |====================            |
    1935.877     1245     988.6       55    SwPowerCap   |====================            |
    1990.636     1252     987.7       55    SwPowerCap   |====================            |
    2043.520     1252     987.7       55    SwPowerCap   |====================            |
    2094.257     1237     986.9       55    SwPowerCap   |====================            |
    2145.058     1237     986.9       55    SwPowerCap   |====================            |
    2195.759     1237     984.6       56    SwPowerCap   |====================            |
    2246.603     1237     984.6       56    SwPowerCap   |====================            |
    2297.403     1237     984.7       56    SwPowerCap   |====================            |
    2348.400     1237     984.7       56    SwPowerCap   |====================            |
    2399.198     1237     986.2       56    SwPowerCap   |====================            |
    2450.196     1237     986.2       56    SwPowerCap   |====================            |
    2501.030     1237     986.6       56    SwPowerCap   |====================            |
    2551.971     1237     986.6       56    SwPowerCap   |====================            |
    2602.769     1237     987.8       56    SwPowerCap   |====================            |
    2653.766     1237     987.8       56    SwPowerCap   |====================            |
    2704.594     1237     987.1       56    SwPowerCap   |====================            |
    2755.561     1237     987.1       56    SwPowerCap   |====================            |
    2806.374     1237     986.5       56    SwPowerCap   |====================            |
    2857.325     1237     986.5       56    SwPowerCap   |====================            |
    2908.142     1237     986.3       56    SwPowerCap   |====================            |
    2959.127     1237     986.3       56    SwPowerCap   |====================            |
    3009.950     1252     987.1       56    SwPowerCap   |====================            |
    3061.842     1252     987.1       56    SwPowerCap   |====================            |
    3112.563     1252     989.7       56    SwPowerCap   |====================            |
    3163.308     1252     989.7       56    SwPowerCap   |====================            |
    3214.026     1245     989.8       56    SwPowerCap   |====================            |
    3265.905     1245     989.8       56    SwPowerCap   |====================            |
    3316.714     1237     989.2       56    SwPowerCap   |====================            |
    3367.575     1237     989.2       56    SwPowerCap   |====================            |
    3418.248     1237     988.3       56    SwPowerCap   |====================            |
    3469.090     1237     988.3       56    SwPowerCap   |====================            |
    3519.765     1252     988.6       56    SwPowerCap   |====================            |
    3570.613     1252     988.6       56    SwPowerCap   |====================            |
    3621.287     1237     988.1       56    SwPowerCap   |====================            |
    3672.085     1237     988.1       56    SwPowerCap   |====================            |
    3725.836     1245     988.2       56    SwPowerCap   |====================            |
    3776.697     1245     988.2       56    SwPowerCap   |====================            |
    3827.496     1237     988.3       56    SwPowerCap   |====================            |
    3878.277     1237     988.3       56    SwPowerCap   |====================            |
Average Runtime: 216.37 us
Average Throughput: 5081.62 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3888.563 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3812 J (avg 980.5 W over window)
SM Clock: avg 1283.5 MHz sd 139.6 MHz min 1230 MHz max 1965 MHz
Power: avg 887.0 W min 242.303 W max 1011.68 W
Temp: avg 41.9 C min 27 C max 45 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.106     1965     242.3       27          none   |================================|
      51.167     1965     283.0       27          none   |================================|
     101.837     1965     283.0       27          none   |================================|
     152.695     1245     364.7       36    SwPowerCap   |====================            |
     223.817     1245     364.7       36    SwPowerCap   |====================            |
     274.656     1327     444.2       37    SwPowerCap   |======================          |
     325.492     1327     444.2       37    SwPowerCap   |======================          |
     376.292     1327     522.6       39    SwPowerCap   |======================          |
     427.018     1327     522.6       39    SwPowerCap   |======================          |
     477.855     1297     593.4       40    SwPowerCap   |=====================           |
     528.554     1297     593.4       40    SwPowerCap   |=====================           |
     579.296     1230     672.9       40    SwPowerCap   |====================            |
     630.015     1230     672.9       40    SwPowerCap   |====================            |
     680.808     1245     731.8       40    SwPowerCap   |====================            |
     731.573     1245     731.8       40    SwPowerCap   |====================            |
     782.416     1245     808.7       41    SwPowerCap   |====================            |
     833.256     1245     808.7       41    SwPowerCap   |====================            |
     884.086     1260     895.7       41    SwPowerCap   |=====================           |
     934.905     1260     895.7       41    SwPowerCap   |=====================           |
     985.760     1267     959.2       42    SwPowerCap   |=====================           |
    1036.600     1267     959.2       42    SwPowerCap   |=====================           |
    1087.253     1245    1011.7       42    SwPowerCap   |====================            |
    1138.082     1245    1011.7       42    SwPowerCap   |====================            |
    1189.917     1252    1000.2       42    SwPowerCap   |====================            |
    1240.765     1252    1000.2       42    SwPowerCap   |====================            |
    1291.595     1245     996.7       42    SwPowerCap   |====================            |
    1342.414     1245     996.7       42    SwPowerCap   |====================            |
    1393.295     1260     993.3       43    SwPowerCap   |=====================           |
    1444.051     1245     993.3       43    SwPowerCap   |====================            |
    1494.842     1245     988.2       43    SwPowerCap   |====================            |
    1545.589     1252     991.4       43    SwPowerCap   |====================            |
    1596.396     1252     991.4       43    SwPowerCap   |====================            |
    1647.145     1245     993.1       43    SwPowerCap   |====================            |
    1698.052     1245     993.1       43    SwPowerCap   |====================            |
    1748.866     1245     993.7       43    SwPowerCap   |====================            |
    1800.803     1245     993.7       43    SwPowerCap   |====================            |
    1851.728     1245     993.4       43    SwPowerCap   |====================            |
    1902.560     1245     993.4       43    SwPowerCap   |====================            |
    1953.470     1252     992.2       43    SwPowerCap   |====================            |
    2004.545     1252     992.2       43    SwPowerCap   |====================            |
    2055.489     1260     991.7       43    SwPowerCap   |=====================           |
    2106.296     1260     991.7       43    SwPowerCap   |=====================           |
    2157.244     1245     991.2       43    SwPowerCap   |====================            |
    2208.053     1245     991.2       43    SwPowerCap   |====================            |
    2258.920     1245     991.5       43    SwPowerCap   |====================            |
    2309.851     1245     991.5       43    SwPowerCap   |====================            |
    2360.735     1245     991.7       44    SwPowerCap   |====================            |
    2411.600     1245     991.7       44    SwPowerCap   |====================            |
    2462.394     1245     991.7       44    SwPowerCap   |====================            |
    2513.287     1245     991.7       44    SwPowerCap   |====================            |
    2564.053     1252     991.4       44    SwPowerCap   |====================            |
    2614.872     1252     991.4       44    SwPowerCap   |====================            |
    2665.616     1245     990.7       44    SwPowerCap   |====================            |
    2716.498     1245     990.7       44    SwPowerCap   |====================            |
    2767.336     1260     990.7       44    SwPowerCap   |=====================           |
    2818.233     1260     990.7       44    SwPowerCap   |=====================           |
    2869.089     1245     991.0       44    SwPowerCap   |====================            |
    2919.918     1245     991.0       44    SwPowerCap   |====================            |
    2970.753     1252     991.5       44    SwPowerCap   |====================            |
    3021.729     1252     991.5       44    SwPowerCap   |====================            |
    3072.646     1245     991.7       44    SwPowerCap   |====================            |
    3123.434     1245     991.7       44    SwPowerCap   |====================            |
    3174.294     1260     992.5       44    SwPowerCap   |=====================           |
    3225.115     1260     992.5       44    SwPowerCap   |=====================           |
    3275.967     1252     992.1       44    SwPowerCap   |====================            |
    3326.788     1252     992.1       44    SwPowerCap   |====================            |
    3377.627     1252     991.3       44    SwPowerCap   |====================            |
    3428.456     1252     991.3       44    SwPowerCap   |====================            |
    3479.261     1245     991.5       44    SwPowerCap   |====================            |
    3531.118     1245     991.5       44    SwPowerCap   |====================            |
    3581.894     1260     991.2       44    SwPowerCap   |=====================           |
    3632.677     1260     991.2       44    SwPowerCap   |=====================           |
    3683.466     1267     992.0       45    SwPowerCap   |=====================           |
    3735.283     1267     992.0       45    SwPowerCap   |=====================           |
    3787.274     1252     992.5       44    SwPowerCap   |====================            |
    3837.964     1252     992.5       44    SwPowerCap   |====================            |
Average Runtime: 215.079 us
Average Throughput: 5112.12 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3979.821 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3939 J (avg 989.9 W over window)
SM Clock: avg 1348.0 MHz sd 124.1 MHz min 1290 MHz max 1965 MHz
Power: avg 884.3 W min 248.271 W max 1008.23 W
Temp: avg 42.7 C min 28 C max 45 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.121     1965     248.3       28          none   |================================|
      53.584     1965     252.2       28          none   |================================|
     104.462     1965     252.2       28          none   |================================|
     155.362     1327     330.1       34    SwPowerCap   |======================          |
     206.214     1327     330.1       34    SwPowerCap   |======================          |
     257.122     1312     401.8       37    SwPowerCap   |=====================           |
     307.987     1312     401.8       37    SwPowerCap   |=====================           |
     358.848     1372     497.0       39    SwPowerCap   |======================          |
     409.727     1357     497.0       39    SwPowerCap   |======================          |
     460.658     1357     560.7       40    SwPowerCap   |======================          |
     511.509     1290     640.2       41    SwPowerCap   |=====================           |
     562.373     1290     640.2       41    SwPowerCap   |=====================           |
     614.154     1312     706.2       42    SwPowerCap   |=====================           |
     666.995     1312     706.2       42    SwPowerCap   |=====================           |
     717.791     1312     792.4       42    SwPowerCap   |=====================           |
     768.684     1312     792.4       42    SwPowerCap   |=====================           |
     819.518     1312     850.2       42    SwPowerCap   |=====================           |
     870.369     1312     850.2       42    SwPowerCap   |=====================           |
     921.183     1335     939.6       42    SwPowerCap   |======================          |
     971.999     1335     939.6       42    SwPowerCap   |======================          |
    1023.053     1312    1008.2       42    SwPowerCap   |=====================           |
    1073.796     1312    1008.2       42    SwPowerCap   |=====================           |
    1124.655     1335     996.4       43    SwPowerCap   |======================          |
    1175.468     1335     996.4       43    SwPowerCap   |======================          |
    1226.332     1312     996.0       43    SwPowerCap   |=====================           |
    1277.180     1312     996.0       43    SwPowerCap   |=====================           |
    1328.010     1327     989.0       43    SwPowerCap   |======================          |
    1378.797     1327     989.0       43    SwPowerCap   |======================          |
    1429.650     1327     985.0       43    SwPowerCap   |======================          |
    1480.530     1327     985.0       43    SwPowerCap   |======================          |
    1531.312     1312     984.5       44    SwPowerCap   |=====================           |
    1582.211     1312     984.5       44    SwPowerCap   |=====================           |
    1632.912     1312     986.2       44    SwPowerCap   |=====================           |
    1683.748     1312     986.2       44    SwPowerCap   |=====================           |
    1734.513     1335     988.5       44    SwPowerCap   |======================          |
    1785.344     1335     988.5       44    SwPowerCap   |======================          |
    1836.110     1335     989.0       44    SwPowerCap   |======================          |
    1886.872     1335     989.0       44    SwPowerCap   |======================          |
    1937.677     1312     987.6       44    SwPowerCap   |=====================           |
    1988.404     1312     987.6       44    SwPowerCap   |=====================           |
    2039.375     1335     988.8       44    SwPowerCap   |======================          |
    2090.043     1335     988.8       44    SwPowerCap   |======================          |
    2140.925     1327     987.2       44    SwPowerCap   |======================          |
    2191.655     1327     987.2       44    SwPowerCap   |======================          |
    2242.666     1312     986.3       44    SwPowerCap   |=====================           |
    2293.375     1312     986.3       44    SwPowerCap   |=====================           |
    2344.269     1327     986.8       44    SwPowerCap   |======================          |
    2394.971     1327     986.8       44    SwPowerCap   |======================          |
    2445.955     1335     987.7       45    SwPowerCap   |======================          |
    2496.677     1335     987.7       45    SwPowerCap   |======================          |
    2547.503     1327     988.2       45    SwPowerCap   |======================          |
    2602.228     1327     988.2       45    SwPowerCap   |======================          |
    2656.093     1327     987.4       45    SwPowerCap   |======================          |
    2706.933     1327     987.4       45    SwPowerCap   |======================          |
    2757.892     1312     987.9       45    SwPowerCap   |=====================           |
    2808.866     1312     987.9       45    SwPowerCap   |=====================           |
    2859.807     1327     988.0       45    SwPowerCap   |======================          |
    2910.728     1312     988.0       45    SwPowerCap   |=====================           |
    2961.600     1312     988.0       45    SwPowerCap   |=====================           |
    3012.669     1327     988.3       45    SwPowerCap   |======================          |
    3063.465     1327     988.3       45    SwPowerCap   |======================          |
    3114.386     1312     987.6       45    SwPowerCap   |=====================           |
    3165.296     1312     987.6       45    SwPowerCap   |=====================           |
    3216.216     1327     987.5       45    SwPowerCap   |======================          |
    3267.125     1327     987.5       45    SwPowerCap   |======================          |
    3318.049     1327     986.6       45    SwPowerCap   |======================          |
    3368.998     1327     986.6       45    SwPowerCap   |======================          |
    3419.918     1335     986.5       45    SwPowerCap   |======================          |
    3470.846     1335     986.5       45    SwPowerCap   |======================          |
    3521.717     1312     987.2       45    SwPowerCap   |=====================           |
    3572.692     1312     987.2       45    SwPowerCap   |=====================           |
    3623.484     1327     988.0       45    SwPowerCap   |======================          |
    3674.391     1327     988.0       45    SwPowerCap   |======================          |
    3725.283     1327     987.8       45    SwPowerCap   |======================          |
    3776.251     1327     987.8       45    SwPowerCap   |======================          |
    3827.118     1327     987.6       45    SwPowerCap   |======================          |
    3878.090     1327     987.6       45    SwPowerCap   |======================          |
    3929.019     1327     987.7       45    SwPowerCap   |======================          |
Average Runtime: 220.299 us
Average Throughput: 4990.99 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3762.553 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3668 J (avg 975.0 W over window)
SM Clock: avg 1385.9 MHz sd 81.4 MHz min 1335 MHz max 1965 MHz
Power: avg 884.9 W min 250.913 W max 1017.24 W
Temp: avg 44.4 C min 30 C max 47 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.159     1965     250.9       30          none   |================================|
      51.764     1620     281.7       30          none   |==========================      |
     102.462     1620     281.7       30          none   |==========================      |
     153.301     1440     366.3       39    SwPowerCap   |=======================         |
     203.976     1440     366.3       39    SwPowerCap   |=======================         |
     254.816     1402     446.6       41    SwPowerCap   |=======================         |
     305.520     1402     446.6       41    SwPowerCap   |=======================         |
     356.349     1417     527.1       42    SwPowerCap   |=======================         |
     407.048     1417     527.1       42    SwPowerCap   |=======================         |
     458.010     1372     603.5       43    SwPowerCap   |======================          |
     508.702     1372     603.5       43    SwPowerCap   |======================          |
     559.650     1335     672.6       43    SwPowerCap   |======================          |
     610.331     1335     672.6       43    SwPowerCap   |======================          |
     661.352     1357     745.3       43    SwPowerCap   |======================          |
     712.068     1357     745.3       43    SwPowerCap   |======================          |
     763.062     1342     818.7       44    SwPowerCap   |======================          |
     813.759     1342     818.7       44    SwPowerCap   |======================          |
     864.788     1380     893.7       44    SwPowerCap   |======================          |
     915.462     1380     893.7       44    SwPowerCap   |======================          |
     965.619     1387     970.3       45    SwPowerCap   |=======================         |
    1016.388     1387     970.3       45    SwPowerCap   |=======================         |
    1067.391     1357    1017.2       44    SwPowerCap   |======================          |
    1118.157     1357    1017.2       44    SwPowerCap   |======================          |
    1169.063     1380    1003.3       45    SwPowerCap   |======================          |
    1219.837     1380    1003.3       45    SwPowerCap   |======================          |
    1270.695     1357     995.1       45    SwPowerCap   |======================          |
    1321.467     1357     995.1       45    SwPowerCap   |======================          |
    1372.304     1387     989.0       45    SwPowerCap   |=======================         |
    1423.137     1387     989.0       45    SwPowerCap   |=======================         |
    1474.009     1380     985.7       45    SwPowerCap   |======================          |
    1525.921     1380     985.7       45    SwPowerCap   |======================          |
    1576.763     1365     988.0       45    SwPowerCap   |======================          |
    1627.606     1365     988.0       45    SwPowerCap   |======================          |
    1678.474     1357     990.8       45    SwPowerCap   |======================          |
    1729.306     1357     990.8       45    SwPowerCap   |======================          |
    1780.149     1357     990.5       45    SwPowerCap   |======================          |
    1830.992     1357     990.5       45    SwPowerCap   |======================          |
    1881.844     1365     989.6       45    SwPowerCap   |======================          |
    1932.688     1365     989.6       45    SwPowerCap   |======================          |
    1983.662     1357     987.2       46    SwPowerCap   |======================          |
    2034.414     1357     987.2       46    SwPowerCap   |======================          |
    2085.263     1365     988.7       46    SwPowerCap   |======================          |
    2135.983     1365     988.7       46    SwPowerCap   |======================          |
    2186.840     1365     990.1       46    SwPowerCap   |======================          |
    2237.648     1365     990.1       46    SwPowerCap   |======================          |
    2288.452     1365     990.3       46    SwPowerCap   |======================          |
    2339.267     1365     990.3       46    SwPowerCap   |======================          |
    2389.976     1372     991.6       46    SwPowerCap   |======================          |
    2440.882     1372     991.6       46    SwPowerCap   |======================          |
    2491.588     1387     991.4       46    SwPowerCap   |=======================         |
    2542.512     1387     991.4       46    SwPowerCap   |=======================         |
    2593.209     1380     991.8       46    SwPowerCap   |======================          |
    2644.205     1380     991.8       46    SwPowerCap   |======================          |
    2694.917     1365     991.3       46    SwPowerCap   |======================          |
    2745.895     1365     991.3       46    SwPowerCap   |======================          |
    2796.579     1365     992.1       46    SwPowerCap   |======================          |
    2847.533     1365     992.1       46    SwPowerCap   |======================          |
    2898.205     1387     992.3       46    SwPowerCap   |=======================         |
    2949.203     1387     992.3       46    SwPowerCap   |=======================         |
    3000.067     1387     992.6       46    SwPowerCap   |=======================         |
    3051.001     1387     992.6       46    SwPowerCap   |=======================         |
    3101.705     1357     992.1       47    SwPowerCap   |======================          |
    3152.611     1335     992.1       47    SwPowerCap   |======================          |
    3203.330     1335     991.0       46    SwPowerCap   |======================          |
    3254.205     1365     991.0       46    SwPowerCap   |======================          |
    3304.921     1365     991.0       46    SwPowerCap   |======================          |
    3355.774     1380     991.0       47    SwPowerCap   |======================          |
    3406.455     1380     991.0       47    SwPowerCap   |======================          |
    3457.343     1357     991.0       47    SwPowerCap   |======================          |
    3508.065     1357     991.0       47    SwPowerCap   |======================          |
    3559.082     1365     990.2       47    SwPowerCap   |======================          |
    3609.787     1365     990.2       47    SwPowerCap   |======================          |
    3660.734     1365     990.8       47    SwPowerCap   |======================          |
    3711.467     1365     990.8       47    SwPowerCap   |======================          |
Average Runtime: 208.555 us
Average Throughput: 5272.05 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3987.838 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3916 J (avg 982.1 W over window)
SM Clock: avg 1344.5 MHz sd 125.7 MHz min 1245 MHz max 1965 MHz
Power: avg 887.2 W min 247.492 W max 1013.26 W
Temp: avg 42.3 C min 27 C max 45 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.140     1965     247.6       28          none   |================================|
      52.137     1965     247.5       27          none   |================================|
     102.911     1965     247.5       27          none   |================================|
     153.731     1350     339.0       37          none   |======================          |
     204.685     1335     339.0       37          none   |======================          |
     255.475     1335     420.0       38    SwPowerCap   |======================          |
     306.306     1365     420.0       38    SwPowerCap   |======================          |
     357.124     1365     495.7       39    SwPowerCap   |======================          |
     407.920     1372     563.6       40    SwPowerCap   |======================          |
     458.706     1372     563.6       40    SwPowerCap   |======================          |
     509.474     1245     647.6       40    SwPowerCap   |====================            |
     567.413     1245     647.6       40    SwPowerCap   |====================            |
     625.328     1282     720.3       41    SwPowerCap   |=====================           |
     679.295     1282     720.3       41    SwPowerCap   |=====================           |
     730.106     1305     791.7       41    SwPowerCap   |=====================           |
     781.029     1305     791.7       41    SwPowerCap   |=====================           |
     831.902     1335     865.3       41    SwPowerCap   |======================          |
     883.730     1335     865.3       41    SwPowerCap   |======================          |
     934.594     1335     939.6       42    SwPowerCap   |======================          |
     985.347     1335     939.6       42    SwPowerCap   |======================          |
    1036.225     1312    1013.3       42    SwPowerCap   |=====================           |
    1086.948     1312    1013.3       42    SwPowerCap   |=====================           |
    1137.864     1342     998.7       42    SwPowerCap   |======================          |
    1188.708     1342     998.7       42    SwPowerCap   |======================          |
    1239.756     1312     994.2       42    SwPowerCap   |=====================           |
    1290.605     1312     994.2       42    SwPowerCap   |=====================           |
    1341.489     1312     989.1       43    SwPowerCap   |=====================           |
    1392.329     1312     989.1       43    SwPowerCap   |=====================           |
    1443.132     1335     982.3       43    SwPowerCap   |======================          |
    1493.968     1335     982.3       43    SwPowerCap   |======================          |
    1544.879     1312     982.2       43    SwPowerCap   |=====================           |
    1595.654     1312     982.2       43    SwPowerCap   |=====================           |
    1646.412     1312     985.7       43    SwPowerCap   |=====================           |
    1697.277     1312     985.7       43    SwPowerCap   |=====================           |
    1748.004     1327     987.1       43    SwPowerCap   |======================          |
    1798.866     1327     987.1       43    SwPowerCap   |======================          |
    1849.669     1312     988.9       44    SwPowerCap   |=====================           |
    1900.481     1312     988.9       44    SwPowerCap   |=====================           |
    1951.360     1312     988.7       44    SwPowerCap   |=====================           |
    2002.091     1312     988.7       44    SwPowerCap   |=====================           |
    2052.867     1335     990.2       44    SwPowerCap   |======================          |
    2103.575     1335     990.2       44    SwPowerCap   |======================          |
    2154.489     1312     990.3       44    SwPowerCap   |=====================           |
    2205.339     1312     990.3       44    SwPowerCap   |=====================           |
    2256.332     1312     989.2       44    SwPowerCap   |=====================           |
    2306.996     1312     989.2       44    SwPowerCap   |=====================           |
    2357.959     1312     988.6       44    SwPowerCap   |=====================           |
    2408.670     1327     989.2       44    SwPowerCap   |======================          |
    2459.628     1327     989.2       44    SwPowerCap   |======================          |
    2510.335     1327     990.2       44    SwPowerCap   |======================          |
    2561.313     1327     990.2       44    SwPowerCap   |======================          |
    2612.011     1327     988.3       44    SwPowerCap   |======================          |
    2662.873     1327     988.3       44    SwPowerCap   |======================          |
    2713.581     1312     989.8       44    SwPowerCap   |=====================           |
    2764.456     1312     989.8       44    SwPowerCap   |=====================           |
    2815.122     1312     989.2       44    SwPowerCap   |=====================           |
    2865.919     1312     989.2       44    SwPowerCap   |=====================           |
    2916.707     1312     989.6       44    SwPowerCap   |=====================           |
    2967.436     1312     989.6       44    SwPowerCap   |=====================           |
    3018.258     1312     987.2       44    SwPowerCap   |=====================           |
    3069.053     1312     987.2       44    SwPowerCap   |=====================           |
    3119.910     1312     986.6       44    SwPowerCap   |=====================           |
    3170.646     1312     986.6       44    SwPowerCap   |=====================           |
    3221.558     1312     986.3       45    SwPowerCap   |=====================           |
    3272.367     1312     986.3       45    SwPowerCap   |=====================           |
    3323.230     1312     988.2       45    SwPowerCap   |=====================           |
    3374.093     1312     988.2       45    SwPowerCap   |=====================           |
    3425.338     1312     989.9       44    SwPowerCap   |=====================           |
    3476.025     1312     989.9       44    SwPowerCap   |=====================           |
    3529.994     1312     989.2       44    SwPowerCap   |=====================           |
    3580.984     1312     989.2       44    SwPowerCap   |=====================           |
    3631.864     1335     988.6       44    SwPowerCap   |======================          |
    3682.799     1335     988.6       44    SwPowerCap   |======================          |
    3733.619     1335     987.4       44    SwPowerCap   |======================          |
    3784.537     1335     987.4       44    SwPowerCap   |======================          |
    3835.389     1312     986.9       45    SwPowerCap   |=====================           |
    3886.235     1312     986.9       45    SwPowerCap   |=====================           |
    3937.132     1327     987.6       45    SwPowerCap   |======================          |
Average Runtime: 220.559 us
Average Throughput: 4985.12 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3920.851 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3891 J (avg 992.5 W over window)
SM Clock: avg 1263.1 MHz sd 117.9 MHz min 1170 MHz max 1965 MHz
Power: avg 886.0 W min 253.022 W max 1000.93 W
Temp: avg 42.7 C min 29 C max 45 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.168     1965     253.2       29          none   |================================|
      51.773     1965     253.0       29          none   |================================|
     102.546     1297     253.0       29          none   |=====================           |
     152.586     1297     335.2       38    SwPowerCap   |=====================           |
     203.299     1297     335.2       38    SwPowerCap   |=====================           |
     275.605     1297     415.5       40    SwPowerCap   |=====================           |
     326.442     1312     494.0       41    SwPowerCap   |=====================           |
     395.430     1312     494.0       41    SwPowerCap   |=====================           |
     446.339     1312     571.9       41    SwPowerCap   |=====================           |
     497.063     1312     571.9       41    SwPowerCap   |=====================           |
     547.914     1170     645.8       41    SwPowerCap   |===================             |
     598.611     1170     645.8       41    SwPowerCap   |===================             |
     649.599     1230     717.5       42    SwPowerCap   |====================            |
     700.286     1230     717.5       42    SwPowerCap   |====================            |
     751.240     1237     789.9       42    SwPowerCap   |====================            |
     801.915     1237     789.9       42    SwPowerCap   |====================            |
     852.935     1237     851.1       43    SwPowerCap   |====================            |
     904.636     1237     851.1       43    SwPowerCap   |====================            |
     955.728     1237     936.1       43    SwPowerCap   |====================            |
    1006.524     1237     996.7       43    SwPowerCap   |====================            |
    1057.591     1237     996.7       43    SwPowerCap   |====================            |
    1108.343     1237    1000.9       43    SwPowerCap   |====================            |
    1159.371     1237    1000.9       43    SwPowerCap   |====================            |
    1210.101     1237     996.8       43    SwPowerCap   |====================            |
    1261.085     1237     996.8       43    SwPowerCap   |====================            |
    1311.854     1237     992.3       43    SwPowerCap   |====================            |
    1362.767     1237     992.3       43    SwPowerCap   |====================            |
    1413.536     1237     987.2       43    SwPowerCap   |====================            |
    1464.517     1237     987.2       43    SwPowerCap   |====================            |
    1515.289     1237     984.8       43    SwPowerCap   |====================            |
    1566.235     1237     984.8       43    SwPowerCap   |====================            |
    1617.028     1237     987.5       43    SwPowerCap   |====================            |
    1683.144     1237     987.5       43    SwPowerCap   |====================            |
    1733.913     1237     987.7       43    SwPowerCap   |====================            |
    1784.972     1237     987.7       43    SwPowerCap   |====================            |
    1835.746     1237     987.6       43    SwPowerCap   |====================            |
    1886.716     1237     987.6       43    SwPowerCap   |====================            |
    1937.569     1237     987.6       44    SwPowerCap   |====================            |
    1988.484     1237     987.6       44    SwPowerCap   |====================            |
    2039.565     1237     985.6       44    SwPowerCap   |====================            |
    2090.497     1237     985.6       44    SwPowerCap   |====================            |
    2141.442     1237     985.2       44    SwPowerCap   |====================            |
    2192.436     1237     985.2       44    SwPowerCap   |====================            |
    2243.290     1237     986.7       44    SwPowerCap   |====================            |
    2294.126     1237     986.7       44    SwPowerCap   |====================            |
    2345.045     1237     987.6       44    SwPowerCap   |====================            |
    2395.807     1237     987.6       44    SwPowerCap   |====================            |
    2446.663     1237     988.2       44    SwPowerCap   |====================            |
    2497.509     1237     988.2       44    SwPowerCap   |====================            |
    2548.295     1237     989.4       44    SwPowerCap   |====================            |
    2599.135     1237     989.4       44    SwPowerCap   |====================            |
    2649.978     1245     988.1       44    SwPowerCap   |====================            |
    2700.722     1245     988.1       44    SwPowerCap   |====================            |
    2751.733     1237     988.6       44    SwPowerCap   |====================            |
    2802.485     1237     988.6       44    SwPowerCap   |====================            |
    2853.554     1237     990.2       44    SwPowerCap   |====================            |
    2904.292     1245     990.2       44    SwPowerCap   |====================            |
    2955.308     1245     990.7       44    SwPowerCap   |====================            |
    3006.179     1237     990.7       44    SwPowerCap   |====================            |
    3057.251     1237     991.4       44    SwPowerCap   |====================            |
    3107.971     1237     991.6       44    SwPowerCap   |====================            |
    3159.004     1237     991.6       44    SwPowerCap   |====================            |
    3209.817     1252     990.3       44    SwPowerCap   |====================            |
    3260.860     1252     990.3       44    SwPowerCap   |====================            |
    3311.619     1237     990.5       44    SwPowerCap   |====================            |
    3362.538     1237     990.5       44    SwPowerCap   |====================            |
    3413.285     1267     990.4       45    SwPowerCap   |=====================           |
    3464.232     1267     990.4       45    SwPowerCap   |=====================           |
    3514.993     1237     990.0       44    SwPowerCap   |====================            |
    3565.910     1237     990.0       44    SwPowerCap   |====================            |
    3616.678     1237     990.7       44    SwPowerCap   |====================            |
    3667.577     1237     990.7       44    SwPowerCap   |====================            |
    3718.343     1237     990.1       45    SwPowerCap   |====================            |
    3769.370     1237     990.1       45    SwPowerCap   |====================            |
    3820.144     1245     989.6       45    SwPowerCap   |====================            |
    3870.385     1245     989.6       45    SwPowerCap   |====================            |
Average Runtime: 215.579 us
Average Throughput: 5100.26 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4024.555 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3934 J (avg 977.7 W over window)
SM Clock: avg 1210.0 MHz sd 124.2 MHz min 1162 MHz max 1965 MHz
Power: avg 890.4 W min 246.536 W max 1007.35 W
Temp: avg 45.3 C min 30 C max 48 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.140     1965     246.5       30          none   |================================|
      54.441     1965     246.5       30          none   |================================|
     105.424     1297     336.4       39    SwPowerCap   |=====================           |
     156.334     1297     336.4       39    SwPowerCap   |=====================           |
     207.223     1222     409.7       39    SwPowerCap   |====================            |
     258.117     1222     409.7       39    SwPowerCap   |====================            |
     309.089     1252     485.5       42    SwPowerCap   |====================            |
     359.926     1252     485.5       42    SwPowerCap   |====================            |
     410.898     1237     564.8       42    SwPowerCap   |====================            |
     461.679     1237     564.8       42    SwPowerCap   |====================            |
     512.672     1237     640.9       43    SwPowerCap   |====================            |
     563.467     1237     640.9       43    SwPowerCap   |====================            |
     614.508     1162     711.5       44    SwPowerCap   |===================             |
     665.300     1162     711.5       44    SwPowerCap   |===================             |
     716.387     1170     784.4       44    SwPowerCap   |===================             |
     767.165     1170     784.4       44    SwPowerCap   |===================             |
     818.233     1185     858.2       44    SwPowerCap   |===================             |
     869.016     1185     858.2       44    SwPowerCap   |===================             |
     919.918     1192     933.7       45    SwPowerCap   |===================             |
     970.691     1192     933.7       45    SwPowerCap   |===================             |
    1021.523     1192    1007.3       45    SwPowerCap   |===================             |
    1072.495     1192    1007.3       45    SwPowerCap   |===================             |
    1123.422     1177     999.7       45    SwPowerCap   |===================             |
    1174.215     1177     999.7       45    SwPowerCap   |===================             |
    1225.242     1177     996.2       46    SwPowerCap   |===================             |
    1276.025     1177     996.2       46    SwPowerCap   |===================             |
    1327.103     1192     991.5       46    SwPowerCap   |===================             |
    1379.817     1192     991.5       46    SwPowerCap   |===================             |
    1430.855     1177     987.7       46    SwPowerCap   |===================             |
    1481.591     1177     987.7       46    SwPowerCap   |===================             |
    1532.675     1177     984.4       46    SwPowerCap   |===================             |
    1583.435     1177     984.4       46    SwPowerCap   |===================             |
    1633.489     1185     987.1       46    SwPowerCap   |===================             |
    1684.216     1185     987.1       46    SwPowerCap   |===================             |
    1735.221     1185     989.1       46    SwPowerCap   |===================             |
    1785.988     1185     989.1       46    SwPowerCap   |===================             |
    1836.027     1185     989.8       46    SwPowerCap   |===================             |
    1886.814     1185     989.8       46    SwPowerCap   |===================             |
    1937.739     1177     989.5       46    SwPowerCap   |===================             |
    1988.540     1177     989.5       46    SwPowerCap   |===================             |
    2039.372     1177     987.9       47    SwPowerCap   |===================             |
    2090.355     1177     987.9       47    SwPowerCap   |===================             |
    2141.319     1192     988.7       47    SwPowerCap   |===================             |
    2192.129     1192     988.7       47    SwPowerCap   |===================             |
    2243.213     1177     988.5       47    SwPowerCap   |===================             |
    2293.966     1177     988.5       47    SwPowerCap   |===================             |
    2344.948     1185     989.3       47    SwPowerCap   |===================             |
    2395.761     1185     989.3       47    SwPowerCap   |===================             |
    2446.632     1185     989.0       47    SwPowerCap   |===================             |
    2497.462     1185     989.0       47    SwPowerCap   |===================             |
    2548.305     1177     988.8       47    SwPowerCap   |===================             |
    2599.185     1177     988.8       47    SwPowerCap   |===================             |
    2650.033     1185     988.8       47    SwPowerCap   |===================             |
    2700.939     1185     988.8       47    SwPowerCap   |===================             |
    2751.885     1177     988.2       47    SwPowerCap   |===================             |
    2802.774     1185     988.2       47    SwPowerCap   |===================             |
    2853.684     1185     987.9       47    SwPowerCap   |===================             |
    2904.525     1185     987.9       47    SwPowerCap   |===================             |
    2955.381     1185     988.0       47    SwPowerCap   |===================             |
    3006.168     1192     989.0       47    SwPowerCap   |===================             |
    3056.976     1192     989.0       47    SwPowerCap   |===================             |
    3107.938     1177     989.4       47    SwPowerCap   |===================             |
    3158.859     1177     989.4       47    SwPowerCap   |===================             |
    3209.773     1177     988.8       47    SwPowerCap   |===================             |
    3260.733     1177     988.8       47    SwPowerCap   |===================             |
    3311.588     1185     988.3       47    SwPowerCap   |===================             |
    3362.551     1185     988.3       47    SwPowerCap   |===================             |
    3413.494     1177     988.0       47    SwPowerCap   |===================             |
    3464.479     1177     988.0       47    SwPowerCap   |===================             |
    3515.360     1185     988.2       47    SwPowerCap   |===================             |
    3566.313     1185     988.2       47    SwPowerCap   |===================             |
    3617.241     1185     988.5       48    SwPowerCap   |===================             |
    3668.225     1185     988.5       48    SwPowerCap   |===================             |
    3719.099     1177     988.6       48    SwPowerCap   |===================             |
    3770.044     1177     988.6       48    SwPowerCap   |===================             |
    3820.956     1177     988.3       48    SwPowerCap   |===================             |
    3871.928     1177     988.3       48    SwPowerCap   |===================             |
    3922.826     1185     987.9       48    SwPowerCap   |===================             |
    3973.693     1185     987.9       48    SwPowerCap   |===================             |
Average Runtime: 224.616 us
Average Throughput: 4895.06 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3968.853 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3945 J (avg 994.2 W over window)
SM Clock: avg 1329.7 MHz sd 104.9 MHz min 1290 MHz max 1965 MHz
Power: avg 894.2 W min 268.335 W max 1005.9 W
Temp: avg 56.9 C min 43 C max 59 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.145     1965     268.3       43          none   |================================|
      51.312     1965     268.3       43          none   |================================|
     102.308     1387     349.7       50    SwPowerCap   |=======================         |
     153.037     1387     349.7       50    SwPowerCap   |=======================         |
     204.059     1305     424.7       52    SwPowerCap   |=====================           |
     254.779     1305     424.7       52    SwPowerCap   |=====================           |
     305.756     1357     501.9       54    SwPowerCap   |======================          |
     356.490     1357     501.9       54    SwPowerCap   |======================          |
     407.436     1357     572.0       55    SwPowerCap   |======================          |
     458.331     1357     572.0       55    SwPowerCap   |======================          |
     509.255     1350     646.7       56    SwPowerCap   |======================          |
     560.032     1350     646.7       56    SwPowerCap   |======================          |
     610.968     1290     726.6       56    SwPowerCap   |=====================           |
     661.664     1290     726.6       56    SwPowerCap   |=====================           |
     712.558     1305     796.6       56    SwPowerCap   |=====================           |
     763.312     1305     796.6       56    SwPowerCap   |=====================           |
     814.256     1290     855.8       56    SwPowerCap   |=====================           |
     864.974     1290     855.8       56    SwPowerCap   |=====================           |
     915.916     1320     939.8       57    SwPowerCap   |=====================           |
     966.608     1320     939.8       57    SwPowerCap   |=====================           |
    1017.545     1320     998.5       57    SwPowerCap   |=====================           |
    1068.270     1320     998.5       57    SwPowerCap   |=====================           |
    1125.235     1312    1005.9       57    SwPowerCap   |=====================           |
    1176.047     1312    1005.9       57    SwPowerCap   |=====================           |
    1226.824     1312    1003.6       57    SwPowerCap   |=====================           |
    1277.623     1312    1003.6       57    SwPowerCap   |=====================           |
    1328.311     1312     999.3       57    SwPowerCap   |=====================           |
    1379.105     1312     999.3       57    SwPowerCap   |=====================           |
    1429.817     1290     993.1       57    SwPowerCap   |=====================           |
    1480.704     1290     993.1       57    SwPowerCap   |=====================           |
    1531.370     1320     988.2       57    SwPowerCap   |=====================           |
    1582.271     1320     988.2       57    SwPowerCap   |=====================           |
    1632.904     1305     990.0       58    SwPowerCap   |=====================           |
    1683.695     1305     990.0       58    SwPowerCap   |=====================           |
    1734.378     1312     993.2       58    SwPowerCap   |=====================           |
    1785.285     1312     993.2       58    SwPowerCap   |=====================           |
    1835.927     1312     994.3       58    SwPowerCap   |=====================           |
    1886.930     1312     994.3       58    SwPowerCap   |=====================           |
    1937.633     1312     994.2       58    SwPowerCap   |=====================           |
    1988.550     1312     994.2       58    SwPowerCap   |=====================           |
    2039.239     1320     992.5       58    SwPowerCap   |=====================           |
    2090.171     1320     992.5       58    SwPowerCap   |=====================           |
    2140.856     1312     992.3       58    SwPowerCap   |=====================           |
    2191.808     1305     992.3       58    SwPowerCap   |=====================           |
    2242.444     1305     991.6       58    SwPowerCap   |=====================           |
    2293.306     1312     991.6       58    SwPowerCap   |=====================           |
    2343.994     1312     991.4       58    SwPowerCap   |=====================           |
    2394.832     1320     992.0       58    SwPowerCap   |=====================           |
    2445.662     1320     992.0       58    SwPowerCap   |=====================           |
    2496.488     1305     991.5       58    SwPowerCap   |=====================           |
    2547.154     1305     991.5       58    SwPowerCap   |=====================           |
    2597.991     1312     991.0       58    SwPowerCap   |=====================           |
    2648.680     1312     991.0       58    SwPowerCap   |=====================           |
    2699.448     1290     991.1       58    SwPowerCap   |=====================           |
    2750.110     1290     991.1       58    SwPowerCap   |=====================           |
    2801.035     1312     990.6       58    SwPowerCap   |=====================           |
    2851.694     1312     990.6       58    SwPowerCap   |=====================           |
    2902.675     1312     990.1       58    SwPowerCap   |=====================           |
    2953.310     1312     990.1       58    SwPowerCap   |=====================           |
    3004.223     1305     991.2       58    SwPowerCap   |=====================           |
    3054.931     1305     991.2       58    SwPowerCap   |=====================           |
    3105.905     1290     990.7       58    SwPowerCap   |=====================           |
    3156.634     1290     990.7       58    SwPowerCap   |=====================           |
    3207.626     1312     991.0       59    SwPowerCap   |=====================           |
    3258.314     1312     991.0       59    SwPowerCap   |=====================           |
    3309.194     1312     991.0       59    SwPowerCap   |=====================           |
    3359.844     1312     991.0       59    SwPowerCap   |=====================           |
    3410.655     1312     990.7       59    SwPowerCap   |=====================           |
    3461.368     1312     990.7       59    SwPowerCap   |=====================           |
    3512.267     1312     990.9       59    SwPowerCap   |=====================           |
    3562.904     1312     990.9       59    SwPowerCap   |=====================           |
    3613.738     1305     990.8       59    SwPowerCap   |=====================           |
    3664.369     1305     990.8       59    SwPowerCap   |=====================           |
    3715.187     1290     990.8       59    SwPowerCap   |=====================           |
    3765.850     1290     990.8       59    SwPowerCap   |=====================           |
    3816.744     1290     990.6       59    SwPowerCap   |=====================           |
    3867.370     1290     990.6       59    SwPowerCap   |=====================           |
    3918.309     1305     990.1       59    SwPowerCap   |=====================           |
Average Runtime: 220.492 us
Average Throughput: 4986.63 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3891.278 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3850 J (avg 989.6 W over window)
SM Clock: avg 1363.5 MHz sd 122.8 MHz min 1305 MHz max 1965 MHz
Power: avg 884.6 W min 252.362 W max 1015.87 W
Temp: avg 44.6 C min 30 C max 47 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.123     1965     252.4       30          none   |================================|
      53.436     1965     264.5       30          none   |================================|
     104.143     1965     264.5       30          none   |================================|
     155.117     1365     352.0       38    SwPowerCap   |======================          |
     205.821     1365     352.0       38    SwPowerCap   |======================          |
     256.780     1372     430.7       40    SwPowerCap   |======================          |
     307.487     1372     430.7       40    SwPowerCap   |======================          |
     358.414     1365     511.5       41    SwPowerCap   |======================          |
     409.128     1365     511.5       41    SwPowerCap   |======================          |
     460.020     1372     586.3       43    SwPowerCap   |======================          |
     510.640     1372     586.3       43    SwPowerCap   |======================          |
     561.440     1365     665.0       43    SwPowerCap   |======================          |
     612.161     1365     665.0       43    SwPowerCap   |======================          |
     664.040     1320     725.2       43    SwPowerCap   |=====================           |
     714.705     1320     725.2       43    SwPowerCap   |=====================           |
     766.476     1335     807.8       44    SwPowerCap   |======================          |
     817.166     1305     807.8       44    SwPowerCap   |=====================           |
     868.095     1305     879.5       44    SwPowerCap   |=====================           |
     918.732     1342     879.5       44    SwPowerCap   |======================          |
     969.696     1342     952.9       44    SwPowerCap   |======================          |
    1020.462     1335    1015.9       45    SwPowerCap   |======================          |
    1071.405     1335    1015.9       45    SwPowerCap   |======================          |
    1123.105     1335    1003.1       45    SwPowerCap   |======================          |
    1174.125     1335    1003.1       45    SwPowerCap   |======================          |
    1225.882     1327     999.6       45    SwPowerCap   |======================          |
    1276.844     1327     999.6       45    SwPowerCap   |======================          |
    1327.624     1335     995.6       45    SwPowerCap   |======================          |
    1378.654     1335     995.6       45    SwPowerCap   |======================          |
    1429.355     1335     991.0       45    SwPowerCap   |======================          |
    1480.337     1335     991.0       45    SwPowerCap   |======================          |
    1531.115     1335     986.9       45    SwPowerCap   |======================          |
    1582.061     1335     986.9       45    SwPowerCap   |======================          |
    1632.770     1335     989.0       46    SwPowerCap   |======================          |
    1683.694     1335     989.0       46    SwPowerCap   |======================          |
    1734.482     1335     990.0       46    SwPowerCap   |======================          |
    1785.358     1335     990.0       46    SwPowerCap   |======================          |
    1836.052     1335     991.5       46    SwPowerCap   |======================          |
    1887.137     1335     991.5       46    SwPowerCap   |======================          |
    1937.758     1335     992.2       46    SwPowerCap   |======================          |
    1988.771     1335     992.2       46    SwPowerCap   |======================          |
    2039.551     1320     991.2       46    SwPowerCap   |=====================           |
    2090.583     1320     991.2       46    SwPowerCap   |=====================           |
    2141.346     1327     991.8       46    SwPowerCap   |======================          |
    2192.377     1327     991.8       46    SwPowerCap   |======================          |
    2243.127     1342     990.4       46    SwPowerCap   |======================          |
    2294.102     1342     990.4       46    SwPowerCap   |======================          |
    2360.039     1350     990.6       46    SwPowerCap   |======================          |
    2410.817     1350     990.6       46    SwPowerCap   |======================          |
    2461.764     1327     991.3       46    SwPowerCap   |======================          |
    2512.520     1327     991.3       46    SwPowerCap   |======================          |
    2563.353     1342     991.1       46    SwPowerCap   |======================          |
    2614.127     1342     991.1       46    SwPowerCap   |======================          |
    2665.993     1342     991.2       46    SwPowerCap   |======================          |
    2716.694     1342     991.2       46    SwPowerCap   |======================          |
    2773.753     1327     991.3       46    SwPowerCap   |======================          |
    2824.569     1342     991.2       47    SwPowerCap   |======================          |
    2874.665     1342     991.2       47    SwPowerCap   |======================          |
    2925.448     1327     991.1       47    SwPowerCap   |======================          |
    2976.411     1327     991.1       47    SwPowerCap   |======================          |
    3027.200     1327     991.1       47    SwPowerCap   |======================          |
    3078.195     1327     991.1       47    SwPowerCap   |======================          |
    3128.896     1327     990.8       47    SwPowerCap   |======================          |
    3178.948     1327     990.8       47    SwPowerCap   |======================          |
    3229.732     1327     991.2       47    SwPowerCap   |======================          |
    3280.781     1327     991.2       47    SwPowerCap   |======================          |
    3331.565     1327     990.4       47    SwPowerCap   |======================          |
    3382.642     1327     990.4       47    SwPowerCap   |======================          |
    3433.376     1342     990.1       47    SwPowerCap   |======================          |
    3484.396     1342     990.1       47    SwPowerCap   |======================          |
    3535.186     1342     990.4       47    SwPowerCap   |======================          |
    3586.153     1342     990.4       47    SwPowerCap   |======================          |
    3636.881     1350     989.9       47    SwPowerCap   |======================          |
    3687.824     1350     989.9       47    SwPowerCap   |======================          |
    3738.569     1350     989.7       47    SwPowerCap   |======================          |
    3789.491     1350     989.7       47    SwPowerCap   |======================          |
    3840.241     1350     989.7       47    SwPowerCap   |======================          |
Average Runtime: 215.686 us
Average Throughput: 5097.74 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3767.588 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3750 J (avg 995.5 W over window)
SM Clock: avg 1395.6 MHz sd 99.4 MHz min 1342 MHz max 1965 MHz
Power: avg 886.7 W min 249.115 W max 1015.32 W
Temp: avg 43.6 C min 29 C max 46 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.120     1965     249.1       29          none   |================================|
      53.630     1965     249.1       29          none   |================================|
     104.543     1492     335.6       38    SwPowerCap   |========================        |
     155.486     1492     335.6       38    SwPowerCap   |========================        |
     206.332     1492     406.4       39    SwPowerCap   |========================        |
     257.253     1492     406.4       39    SwPowerCap   |========================        |
     308.140     1387     491.8       41    SwPowerCap   |=======================         |
     358.990     1387     491.8       41    SwPowerCap   |=======================         |
     409.820     1410     572.5       42    SwPowerCap   |=======================         |
     460.743     1410     572.5       42    SwPowerCap   |=======================         |
     511.603     1342     651.2       42    SwPowerCap   |======================          |
     562.531     1342     651.2       42    SwPowerCap   |======================          |
     613.483     1350     720.0       42    SwPowerCap   |======================          |
     664.381     1350     720.0       42    SwPowerCap   |======================          |
     715.273     1365     793.7       43    SwPowerCap   |======================          |
     766.154     1365     793.7       43    SwPowerCap   |======================          |
     817.055     1357     867.4       43    SwPowerCap   |======================          |
     867.861     1357     867.4       43    SwPowerCap   |======================          |
     918.825     1372     940.3       43    SwPowerCap   |======================          |
     969.663     1372     940.3       43    SwPowerCap   |======================          |
    1020.627     1372    1015.3       44    SwPowerCap   |======================          |
    1071.532     1372    1015.3       44    SwPowerCap   |======================          |
    1122.446     1372    1007.6       44    SwPowerCap   |======================          |
    1173.321     1372    1007.6       44    SwPowerCap   |======================          |
    1224.265     1372    1000.3       44    SwPowerCap   |======================          |
    1275.158     1372    1000.3       44    SwPowerCap   |======================          |
    1325.996     1357     995.8       44    SwPowerCap   |======================          |
    1376.935     1357     995.8       44    SwPowerCap   |======================          |
    1427.727     1372     991.4       44    SwPowerCap   |======================          |
    1478.622     1372     991.4       44    SwPowerCap   |======================          |
    1529.484     1372     986.0       44    SwPowerCap   |======================          |
    1580.383     1372     986.0       44    SwPowerCap   |======================          |
    1631.302     1372     988.7       44    SwPowerCap   |======================          |
    1682.182     1372     988.7       44    SwPowerCap   |======================          |
    1733.077     1372     989.7       44    SwPowerCap   |======================          |
    1783.898     1372     989.7       44    SwPowerCap   |======================          |
    1834.765     1372     989.7       44    SwPowerCap   |======================          |
    1885.530     1372     989.7       44    SwPowerCap   |======================          |
    1935.562     1380     990.1       45    SwPowerCap   |======================          |
    1986.321     1380     990.1       45    SwPowerCap   |======================          |
    2037.145     1380     988.7       45    SwPowerCap   |======================          |
    2087.998     1380     988.7       45    SwPowerCap   |======================          |
    2138.818     1380     988.2       45    SwPowerCap   |======================          |
    2189.652     1380     988.2       45    SwPowerCap   |======================          |
    2240.528     1380     987.7       45    SwPowerCap   |======================          |
    2291.385     1380     987.7       45    SwPowerCap   |======================          |
    2342.171     1380     987.7       45    SwPowerCap   |======================          |
    2393.005     1380     987.7       45    SwPowerCap   |======================          |
    2443.716     1380     988.1       45    SwPowerCap   |======================          |
    2494.532     1380     988.1       45    SwPowerCap   |======================          |
    2546.314     1380     988.4       45    SwPowerCap   |======================          |
    2597.181     1380     988.4       45    SwPowerCap   |======================          |
    2648.138     1380     988.4       45    SwPowerCap   |======================          |
    2698.991     1380     988.4       45    SwPowerCap   |======================          |
    2749.897     1395     990.8       45    SwPowerCap   |=======================         |
    2800.745     1395     990.8       45    SwPowerCap   |=======================         |
    2851.686     1372     990.7       45    SwPowerCap   |======================          |
    2902.646     1372     990.7       45    SwPowerCap   |======================          |
    2953.586     1380     990.2       45    SwPowerCap   |======================          |
    3004.478     1380     990.2       45    SwPowerCap   |======================          |
    3055.400     1365     990.4       45    SwPowerCap   |======================          |
    3106.282     1365     990.4       45    SwPowerCap   |======================          |
    3157.205     1365     991.1       45    SwPowerCap   |======================          |
    3208.050     1365     991.1       45    SwPowerCap   |======================          |
    3258.938     1357     991.1       45    SwPowerCap   |======================          |
    3309.848     1365     991.1       45    SwPowerCap   |======================          |
    3360.696     1365     991.2       46    SwPowerCap   |======================          |
    3411.576     1380     991.4       46    SwPowerCap   |======================          |
    3462.333     1380     991.4       46    SwPowerCap   |======================          |
    3513.229     1357     991.8       46    SwPowerCap   |======================          |
    3564.060     1357     991.8       46    SwPowerCap   |======================          |
    3614.938     1380     991.5       46    SwPowerCap   |======================          |
    3665.843     1380     991.5       46    SwPowerCap   |======================          |
    3716.712     1387     990.4       46    SwPowerCap   |=======================         |
Average Runtime: 208.108 us
Average Throughput: 5283.36 TFLOP/s
```

</details>

## 16384x16384x16384

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3999.738 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3968 J (avg 992.2 W over window)
SM Clock: avg 1180.1 MHz sd 157.9 MHz min 1095 MHz max 1965 MHz
Power: avg 887.7 W min 257.823 W max 1014.65 W
Temp: avg 55.9 C min 42 C max 58 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.156     1965     257.8       42          none   |================================|
      51.755     1965     259.5       42          none   |================================|
     102.516     1965     259.5       42          none   |================================|
     153.120     1170     347.8       50    SwPowerCap   |===================             |
     207.039     1170     347.8       50    SwPowerCap   |===================             |
     257.873     1132     437.3       52    SwPowerCap   |==================              |
     308.773     1132     437.3       52    SwPowerCap   |==================              |
     359.554     1155     501.2       54    SwPowerCap   |===================             |
     410.479     1155     501.2       54    SwPowerCap   |===================             |
     461.255     1140     584.1       55    SwPowerCap   |===================             |
     512.218     1140     584.1       55    SwPowerCap   |===================             |
     562.975     1095     655.7       55    SwPowerCap   |==================              |
     613.857     1095     655.7       55    SwPowerCap   |==================              |
     664.581     1102     739.1       55    SwPowerCap   |==================              |
     715.437     1102     739.1       55    SwPowerCap   |==================              |
     766.228     1147     810.5       55    SwPowerCap   |===================             |
     817.124     1155     810.5       55    SwPowerCap   |===================             |
     867.829     1155     883.3       55    SwPowerCap   |===================             |
     922.667     1155     957.1       56    SwPowerCap   |===================             |
     973.349     1155     957.1       56    SwPowerCap   |===================             |
    1024.127     1185    1014.6       56    SwPowerCap   |===================             |
    1074.814     1185    1014.6       56    SwPowerCap   |===================             |
    1125.607     1147    1002.3       56    SwPowerCap   |===================             |
    1176.356     1147    1002.3       56    SwPowerCap   |===================             |
    1228.098     1155     999.2       56    SwPowerCap   |===================             |
    1278.943     1155     999.2       56    SwPowerCap   |===================             |
    1329.704     1162     993.5       57    SwPowerCap   |===================             |
    1380.646     1162     993.5       57    SwPowerCap   |===================             |
    1431.347     1147     986.9       57    SwPowerCap   |===================             |
    1482.298     1147     986.9       57    SwPowerCap   |===================             |
    1533.006     1162     984.9       57    SwPowerCap   |===================             |
    1584.005     1162     984.9       57    SwPowerCap   |===================             |
    1634.751     1170     987.7       57    SwPowerCap   |===================             |
    1685.678     1170     987.7       57    SwPowerCap   |===================             |
    1736.345     1140     991.3       57    SwPowerCap   |===================             |
    1787.303     1140     991.3       57    SwPowerCap   |===================             |
    1837.979     1162     991.8       57    SwPowerCap   |===================             |
    1890.862     1162     991.8       57    SwPowerCap   |===================             |
    1941.438     1132     991.3       57    SwPowerCap   |==================              |
    1996.291     1132     991.3       57    SwPowerCap   |==================              |
    2047.148     1162     991.3       57    SwPowerCap   |===================             |
    2097.917     1162     991.3       57    SwPowerCap   |===================             |
    2148.678     1155     991.3       57    SwPowerCap   |===================             |
    2205.674     1155     991.3       57    SwPowerCap   |===================             |
    2256.453     1162     991.3       57    SwPowerCap   |===================             |
    2307.253     1162     991.3       57    SwPowerCap   |===================             |
    2362.059     1155     991.1       57    SwPowerCap   |===================             |
    2413.010     1155     991.1       57    SwPowerCap   |===================             |
    2463.773     1162     991.2       57    SwPowerCap   |===================             |
    2514.698     1162     991.2       57    SwPowerCap   |===================             |
    2565.503     1162     991.3       57    SwPowerCap   |===================             |
    2616.497     1162     991.3       57    SwPowerCap   |===================             |
    2668.254     1155     991.0       57    SwPowerCap   |===================             |
    2719.210     1162     991.0       57    SwPowerCap   |===================             |
    2770.021     1162     989.7       57    SwPowerCap   |===================             |
    2820.961     1132     989.7       57    SwPowerCap   |==================              |
    2872.745     1132     989.7       57    SwPowerCap   |==================              |
    2925.608     1140     989.4       57    SwPowerCap   |===================             |
    2976.324     1140     989.4       57    SwPowerCap   |===================             |
    3027.125     1125     989.3       57    SwPowerCap   |==================              |
    3077.828     1125     989.3       57    SwPowerCap   |==================              |
    3128.649     1132     988.8       57    SwPowerCap   |==================              |
    3179.363     1132     988.8       57    SwPowerCap   |==================              |
    3230.230     1132     988.5       58    SwPowerCap   |==================              |
    3281.006     1132     988.5       58    SwPowerCap   |==================              |
    3331.860     1155     988.8       58    SwPowerCap   |===================             |
    3382.588     1155     988.8       58    SwPowerCap   |===================             |
    3433.430     1155     989.2       58    SwPowerCap   |===================             |
    3484.212     1155     989.2       58    SwPowerCap   |===================             |
    3535.117     1162     989.4       58    SwPowerCap   |===================             |
    3585.917     1162     989.4       58    SwPowerCap   |===================             |
    3636.780     1147     990.3       58    SwPowerCap   |===================             |
    3687.568     1147     990.3       58    SwPowerCap   |===================             |
    3738.530     1132     989.9       58    SwPowerCap   |==================              |
    3789.316     1132     989.9       58    SwPowerCap   |==================              |
    3840.217     1147     989.9       58    SwPowerCap   |===================             |
    3895.114     1147     989.9       58    SwPowerCap   |===================             |
    3945.899     1162     990.4       58    SwPowerCap   |===================             |
Average Runtime: 1667.36 us
Average Throughput: 5275.45 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3979.857 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3928 J (avg 987.1 W over window)
SM Clock: avg 1222.3 MHz sd 173.5 MHz min 1162 MHz max 1965 MHz
Power: avg 890.4 W min 244.262 W max 1003.38 W
Temp: avg 44.2 C min 30 C max 46 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.130     1965     244.3       30          none   |================================|
      52.270     1965     244.3       30          none   |================================|
     103.257     1965     303.7       38          none   |================================|
     154.111     1965     303.7       38          none   |================================|
     205.056     1170     380.8       40    SwPowerCap   |===================             |
     255.868     1170     380.8       40    SwPowerCap   |===================             |
     306.874     1260     461.8       42    SwPowerCap   |=====================           |
     357.637     1260     461.8       42    SwPowerCap   |=====================           |
     408.673     1237     539.4       42    SwPowerCap   |====================            |
     459.454     1222     539.4       42    SwPowerCap   |====================            |
     510.473     1222     603.3       43    SwPowerCap   |====================            |
     561.281     1162     689.2       43    SwPowerCap   |===================             |
     612.214     1162     689.2       43    SwPowerCap   |===================             |
     662.972     1177     752.1       43    SwPowerCap   |===================             |
     713.945     1177     752.1       43    SwPowerCap   |===================             |
     764.779     1177     836.0       44    SwPowerCap   |===================             |
     815.742     1177     836.0       44    SwPowerCap   |===================             |
     866.516     1177     911.4       44    SwPowerCap   |===================             |
     917.353     1177     911.4       44    SwPowerCap   |===================             |
     968.249     1185     986.6       44    SwPowerCap   |===================             |
    1020.076     1185     986.6       44    SwPowerCap   |===================             |
    1070.951     1185    1003.4       44    SwPowerCap   |===================             |
    1121.893     1185    1003.4       44    SwPowerCap   |===================             |
    1172.753     1177    1001.3       44    SwPowerCap   |===================             |
    1223.636     1177    1001.3       44    SwPowerCap   |===================             |
    1274.557     1185     996.9       44    SwPowerCap   |===================             |
    1325.541     1185     996.9       44    SwPowerCap   |===================             |
    1376.426     1170     991.8       45    SwPowerCap   |===================             |
    1427.314     1170     991.8       45    SwPowerCap   |===================             |
    1478.178     1185     989.3       45    SwPowerCap   |===================             |
    1529.105     1185     989.3       45    SwPowerCap   |===================             |
    1579.918     1185     991.6       45    SwPowerCap   |===================             |
    1630.823     1185     991.6       45    SwPowerCap   |===================             |
    1681.697     1177     993.0       45    SwPowerCap   |===================             |
    1732.653     1177     993.0       45    SwPowerCap   |===================             |
    1783.552     1185     994.0       45    SwPowerCap   |===================             |
    1834.478     1185     994.0       45    SwPowerCap   |===================             |
    1885.386     1185     993.1       45    SwPowerCap   |===================             |
    1936.243     1185     993.1       45    SwPowerCap   |===================             |
    1987.242     1170     992.4       45    SwPowerCap   |===================             |
    2038.201     1170     992.4       45    SwPowerCap   |===================             |
    2089.112     1185     992.5       45    SwPowerCap   |===================             |
    2140.040     1185     992.5       45    SwPowerCap   |===================             |
    2191.993     1185     992.2       45    SwPowerCap   |===================             |
    2242.914     1185     992.2       45    SwPowerCap   |===================             |
    2293.764     1185     993.4       45    SwPowerCap   |===================             |
    2344.675     1185     993.4       45    SwPowerCap   |===================             |
    2395.550     1185     994.0       45    SwPowerCap   |===================             |
    2446.560     1185     994.0       45    SwPowerCap   |===================             |
    2497.305     1177     993.7       45    SwPowerCap   |===================             |
    2548.106     1177     993.7       45    SwPowerCap   |===================             |
    2598.866     1170     993.8       45    SwPowerCap   |===================             |
    2649.734     1170     993.8       45    SwPowerCap   |===================             |
    2700.545     1185     993.4       45    SwPowerCap   |===================             |
    2752.415     1185     993.4       45    SwPowerCap   |===================             |
    2806.348     1170     993.7       46    SwPowerCap   |===================             |
    2857.308     1170     993.7       46    SwPowerCap   |===================             |
    2908.257     1185     994.3       46    SwPowerCap   |===================             |
    2959.168     1185     994.3       46    SwPowerCap   |===================             |
    3010.221     1177     994.5       46    SwPowerCap   |===================             |
    3061.045     1177     994.5       46    SwPowerCap   |===================             |
    3111.993     1192     993.9       46    SwPowerCap   |===================             |
    3162.867     1192     993.9       46    SwPowerCap   |===================             |
    3213.807     1192     993.6       46    SwPowerCap   |===================             |
    3264.833     1170     993.0       46    SwPowerCap   |===================             |
    3315.766     1170     993.0       46    SwPowerCap   |===================             |
    3366.732     1170     992.4       46    SwPowerCap   |===================             |
    3417.636     1170     992.4       46    SwPowerCap   |===================             |
    3468.629     1170     992.6       46    SwPowerCap   |===================             |
    3519.495     1170     992.6       46    SwPowerCap   |===================             |
    3571.468     1170     991.8       46    SwPowerCap   |===================             |
    3622.326     1170     991.8       46    SwPowerCap   |===================             |
    3673.327     1170     992.3       46    SwPowerCap   |===================             |
    3724.233     1170     992.3       46    SwPowerCap   |===================             |
    3775.160     1170     991.8       46    SwPowerCap   |===================             |
    3826.077     1170     991.8       46    SwPowerCap   |===================             |
    3877.044     1177     991.3       46    SwPowerCap   |===================             |
    3927.974     1177     991.3       46    SwPowerCap   |===================             |
Average Runtime: 1663.01 us
Average Throughput: 5289.25 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4033.541 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4023 J (avg 997.6 W over window)
SM Clock: avg 1245.8 MHz sd 168.3 MHz min 1177 MHz max 1965 MHz
Power: avg 893.0 W min 250.062 W max 1011.99 W
Temp: avg 44.9 C min 31 C max 47 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.121     1965     250.1       31          none   |================================|
      51.109     1965     250.1       31          none   |================================|
     102.030     1965     303.1       31          none   |================================|
     153.005     1965     303.1       31          none   |================================|
     203.948     1207     385.9       41    SwPowerCap   |====================            |
     254.813     1207     385.9       41    SwPowerCap   |====================            |
     305.639     1275     462.6       43    SwPowerCap   |=====================           |
     356.513     1275     462.6       43    SwPowerCap   |=====================           |
     407.392     1252     539.0       43    SwPowerCap   |====================            |
     458.242     1305     539.0       43    SwPowerCap   |=====================           |
     509.066     1305     619.1       44    SwPowerCap   |=====================           |
     559.827     1185     619.1       44    SwPowerCap   |===================             |
     610.780     1185     678.7       44    SwPowerCap   |===================             |
     661.466     1185     760.8       44    SwPowerCap   |===================             |
     712.438     1185     760.8       44    SwPowerCap   |===================             |
     763.190     1185     835.1       45    SwPowerCap   |===================             |
     814.179     1185     835.1       45    SwPowerCap   |===================             |
     865.941     1222     912.9       45    SwPowerCap   |====================            |
     916.745     1222     912.9       45    SwPowerCap   |====================            |
     967.663     1185     970.8       45    SwPowerCap   |===================             |
    1018.514     1185     970.8       45    SwPowerCap   |===================             |
    1069.381     1200    1012.0       45    SwPowerCap   |====================            |
    1120.370     1200    1012.0       45    SwPowerCap   |====================            |
    1171.240     1177    1003.2       45    SwPowerCap   |===================             |
    1222.165     1177    1003.2       45    SwPowerCap   |===================             |
    1273.056     1177    1000.9       45    SwPowerCap   |===================             |
    1323.984     1177    1000.9       45    SwPowerCap   |===================             |
    1374.826     1200     997.4       46    SwPowerCap   |====================            |
    1425.745     1200     997.4       46    SwPowerCap   |====================            |
    1476.494     1200     991.8       46    SwPowerCap   |====================            |
    1527.375     1200     991.8       46    SwPowerCap   |====================            |
    1579.340     1200     993.9       46    SwPowerCap   |====================            |
    1635.355     1200     993.9       46    SwPowerCap   |====================            |
    1686.188     1177     994.9       46    SwPowerCap   |===================             |
    1736.972     1177     994.9       46    SwPowerCap   |===================             |
    1788.875     1200     995.7       46    SwPowerCap   |====================            |
    1839.764     1200     995.7       46    SwPowerCap   |====================            |
    1890.669     1215     995.4       46    SwPowerCap   |====================            |
    1941.447     1215     995.4       46    SwPowerCap   |====================            |
    1992.484     1245     995.1       46    SwPowerCap   |====================            |
    2043.313     1245     995.1       46    SwPowerCap   |====================            |
    2094.241     1192     995.9       46    SwPowerCap   |===================             |
    2144.904     1192     995.9       46    SwPowerCap   |===================             |
    2195.778     1177     996.7       46    SwPowerCap   |===================             |
    2246.700     1177     996.7       46    SwPowerCap   |===================             |
    2297.618     1200     996.6       46    SwPowerCap   |====================            |
    2348.548     1200     996.6       46    SwPowerCap   |====================            |
    2399.378     1222     996.7       46    SwPowerCap   |====================            |
    2450.304     1222     996.7       46    SwPowerCap   |====================            |
    2501.131     1222     996.5       46    SwPowerCap   |====================            |
    2552.071     1222     996.5       46    SwPowerCap   |====================            |
    2602.899     1222     996.9       46    SwPowerCap   |====================            |
    2653.894     1222     996.9       46    SwPowerCap   |====================            |
    2704.812     1192     997.0       46    SwPowerCap   |===================             |
    2755.730     1192     997.0       46    SwPowerCap   |===================             |
    2806.656     1245     996.9       46    SwPowerCap   |====================            |
    2857.555     1245     996.9       46    SwPowerCap   |====================            |
    2908.420     1200     995.3       46    SwPowerCap   |====================            |
    2959.306     1200     995.3       46    SwPowerCap   |====================            |
    3010.246     1192     996.2       46    SwPowerCap   |===================             |
    3061.094     1192     996.2       46    SwPowerCap   |===================             |
    3112.056     1192     995.6       46    SwPowerCap   |===================             |
    3163.007     1237     995.4       47    SwPowerCap   |====================            |
    3213.922     1237     995.4       47    SwPowerCap   |====================            |
    3264.848     1200     995.2       47    SwPowerCap   |====================            |
    3315.693     1200     995.2       47    SwPowerCap   |====================            |
    3367.658     1245     995.1       47    SwPowerCap   |====================            |
    3418.511     1245     995.1       47    SwPowerCap   |====================            |
    3469.452     1177     994.9       47    SwPowerCap   |===================             |
    3520.206     1177     994.9       47    SwPowerCap   |===================             |
    3573.144     1200     994.2       47    SwPowerCap   |====================            |
    3626.958     1200     994.2       47    SwPowerCap   |====================            |
    3677.809     1200     993.9       47    SwPowerCap   |====================            |
    3728.643     1200     993.9       47    SwPowerCap   |====================            |
    3779.509     1200     993.9       47    SwPowerCap   |====================            |
    3830.400     1200     993.9       47    SwPowerCap   |====================            |
    3881.191     1200     994.1       47    SwPowerCap   |====================            |
    3932.092     1200     994.1       47    SwPowerCap   |====================            |
    3982.963     1192     993.7       47    SwPowerCap   |===================             |
Average Runtime: 1668.82 us
Average Throughput: 5270.86 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3812.630 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3777 J (avg 990.7 W over window)
SM Clock: avg 1329.0 MHz sd 130.3 MHz min 1290 MHz max 1965 MHz
Power: avg 888.2 W min 253.347 W max 1017.83 W
Temp: avg 46.5 C min 33 C max 49 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.148     1965     253.3       33          none   |================================|
      52.040     1965     274.2       33          none   |================================|
     102.754     1965     274.2       33          none   |================================|
     153.700     1335     360.0       42    SwPowerCap   |======================          |
     204.471     1335     360.0       42    SwPowerCap   |======================          |
     255.411     1335     439.2       43    SwPowerCap   |======================          |
     306.120     1335     439.2       43    SwPowerCap   |======================          |
     357.023     1335     517.8       44    SwPowerCap   |======================          |
     407.751     1335     517.8       44    SwPowerCap   |======================          |
     458.746     1305     593.8       45    SwPowerCap   |=====================           |
     509.502     1305     593.8       45    SwPowerCap   |=====================           |
     560.578     1297     664.7       45    SwPowerCap   |=====================           |
     611.337     1297     664.7       45    SwPowerCap   |=====================           |
     662.387     1305     740.4       46    SwPowerCap   |=====================           |
     713.118     1305     740.4       46    SwPowerCap   |=====================           |
     763.171     1297     813.6       46    SwPowerCap   |=====================           |
     813.879     1297     813.6       46    SwPowerCap   |=====================           |
     864.809     1305     887.3       46    SwPowerCap   |=====================           |
     915.515     1305     887.3       46    SwPowerCap   |=====================           |
     966.520     1305     961.9       47    SwPowerCap   |=====================           |
    1017.241     1305     961.9       47    SwPowerCap   |=====================           |
    1068.314     1297    1017.8       47    SwPowerCap   |=====================           |
    1119.013     1297    1017.8       47    SwPowerCap   |=====================           |
    1169.899     1305    1004.2       47    SwPowerCap   |=====================           |
    1220.608     1305    1004.2       47    SwPowerCap   |=====================           |
    1271.479     1297    1002.0       47    SwPowerCap   |=====================           |
    1322.218     1297    1002.0       47    SwPowerCap   |=====================           |
    1373.087     1297     996.4       47    SwPowerCap   |=====================           |
    1423.820     1297     996.4       47    SwPowerCap   |=====================           |
    1474.744     1297     991.7       47    SwPowerCap   |=====================           |
    1525.441     1297     991.7       47    SwPowerCap   |=====================           |
    1576.425     1297     995.1       47    SwPowerCap   |=====================           |
    1627.132     1297     995.1       47    SwPowerCap   |=====================           |
    1678.136     1297     994.3       47    SwPowerCap   |=====================           |
    1728.811     1297     994.3       47    SwPowerCap   |=====================           |
    1779.811     1297     994.9       47    SwPowerCap   |=====================           |
    1830.498     1297     994.9       47    SwPowerCap   |=====================           |
    1881.477     1297     995.1       48    SwPowerCap   |=====================           |
    1932.181     1297     995.1       48    SwPowerCap   |=====================           |
    1983.159     1297     994.3       48    SwPowerCap   |=====================           |
    2033.898     1297     994.3       48    SwPowerCap   |=====================           |
    2084.955     1305     995.1       48    SwPowerCap   |=====================           |
    2135.669     1305     995.1       48    SwPowerCap   |=====================           |
    2186.536     1290     997.3       48    SwPowerCap   |=====================           |
    2237.238     1290     997.3       48    SwPowerCap   |=====================           |
    2288.072     1297     996.5       48    SwPowerCap   |=====================           |
    2338.749     1297     996.5       48    SwPowerCap   |=====================           |
    2389.596     1305     996.9       48    SwPowerCap   |=====================           |
    2440.344     1305     996.9       48    SwPowerCap   |=====================           |
    2491.289     1305     997.2       48    SwPowerCap   |=====================           |
    2541.994     1305     997.2       48    SwPowerCap   |=====================           |
    2592.935     1305     997.5       48    SwPowerCap   |=====================           |
    2643.641     1290     997.6       48    SwPowerCap   |=====================           |
    2694.633     1290     997.6       48    SwPowerCap   |=====================           |
    2745.313     1297     998.0       48    SwPowerCap   |=====================           |
    2796.310     1297     998.0       48    SwPowerCap   |=====================           |
    2847.016     1297     997.5       48    SwPowerCap   |=====================           |
    2898.010     1297     997.5       48    SwPowerCap   |=====================           |
    2948.715     1297     997.5       48    SwPowerCap   |=====================           |
    2999.627     1297     997.5       48    SwPowerCap   |=====================           |
    3050.508     1297     997.0       48    SwPowerCap   |=====================           |
    3101.321     1297     997.0       48    SwPowerCap   |=====================           |
    3152.064     1320     995.6       48    SwPowerCap   |=====================           |
    3202.890     1320     995.6       48    SwPowerCap   |=====================           |
    3253.679     1305     995.6       48    SwPowerCap   |=====================           |
    3304.487     1305     995.6       48    SwPowerCap   |=====================           |
    3355.315     1297     996.2       48    SwPowerCap   |=====================           |
    3406.052     1297     996.2       48    SwPowerCap   |=====================           |
    3456.875     1297     995.6       48    SwPowerCap   |=====================           |
    3507.653     1297     995.6       48    SwPowerCap   |=====================           |
    3558.479     1297     995.6       48    SwPowerCap   |=====================           |
    3609.328     1297     995.6       48    SwPowerCap   |=====================           |
    3660.193     1297     995.8       49    SwPowerCap   |=====================           |
    3711.013     1297     995.8       49    SwPowerCap   |=====================           |
    3761.898     1297     995.7       49    SwPowerCap   |=====================           |
Average Runtime: 1583.95 us
Average Throughput: 5553.27 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4027.611 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3972 J (avg 986.4 W over window)
SM Clock: avg 1230.8 MHz sd 124.4 MHz min 1147 MHz max 1965 MHz
Power: avg 893.1 W min 250.111 W max 1011.06 W
Temp: avg 44.3 C min 31 C max 46 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.098     1965     250.1       31          none   |================================|
      52.105     1965     250.1       31          none   |================================|
     103.068     1365     299.4       31          none   |======================          |
     154.027     1252     299.4       31          none   |====================            |
     204.987     1252     378.4       39    SwPowerCap   |====================            |
     255.939     1275     378.4       39    SwPowerCap   |=====================           |
     306.826     1275     456.0       41    SwPowerCap   |=====================           |
     357.728     1312     535.6       42    SwPowerCap   |=====================           |
     408.706     1312     535.6       42    SwPowerCap   |=====================           |
     459.609     1252     612.5       43    SwPowerCap   |====================            |
     510.554     1252     612.5       43    SwPowerCap   |====================            |
     561.482     1155     681.5       43    SwPowerCap   |===================             |
     612.365     1155     681.5       43    SwPowerCap   |===================             |
     663.255     1170     755.9       44    SwPowerCap   |===================             |
     714.076     1170     755.9       44    SwPowerCap   |===================             |
     764.916     1147     828.7       44    SwPowerCap   |===================             |
     815.749     1147     828.7       44    SwPowerCap   |===================             |
     866.576     1207     903.6       44    SwPowerCap   |====================            |
     917.456     1207     903.6       44    SwPowerCap   |====================            |
     968.269     1185     977.5       44    SwPowerCap   |===================             |
    1019.224     1185     977.5       44    SwPowerCap   |===================             |
    1070.110     1185    1011.1       45    SwPowerCap   |===================             |
    1128.139     1185    1011.1       45    SwPowerCap   |===================             |
    1178.849     1192    1001.2       45    SwPowerCap   |===================             |
    1229.823     1192    1001.2       45    SwPowerCap   |===================             |
    1280.465     1185     997.3       45    SwPowerCap   |===================             |
    1331.321     1185     997.3       45    SwPowerCap   |===================             |
    1381.990     1222     992.6       45    SwPowerCap   |====================            |
    1432.891     1222     992.6       45    SwPowerCap   |====================            |
    1483.525     1245     989.6       45    SwPowerCap   |====================            |
    1534.409     1245     989.6       45    SwPowerCap   |====================            |
    1585.074     1192     993.8       45    SwPowerCap   |===================             |
    1643.065     1192     993.8       45    SwPowerCap   |===================             |
    1693.872     1200     994.5       45    SwPowerCap   |====================            |
    1744.798     1200     994.5       45    SwPowerCap   |====================            |
    1795.682     1192     996.5       45    SwPowerCap   |===================             |
    1846.486     1192     996.5       45    SwPowerCap   |===================             |
    1897.410     1222     997.6       45    SwPowerCap   |====================            |
    1948.280     1222     997.6       45    SwPowerCap   |====================            |
    1999.112     1200     997.3       45    SwPowerCap   |====================            |
    2050.032     1200     997.3       45    SwPowerCap   |====================            |
    2100.964     1177     996.2       46    SwPowerCap   |===================             |
    2152.050     1177     996.2       46    SwPowerCap   |===================             |
    2244.665     1177     996.2       46    SwPowerCap   |===================             |
    2295.563     1200     997.1       46    SwPowerCap   |====================            |
    2346.482     1200     997.1       46    SwPowerCap   |====================            |
    2397.368     1222     996.0       46    SwPowerCap   |====================            |
    2448.294     1222     996.0       46    SwPowerCap   |====================            |
    2499.211     1237     996.1       46    SwPowerCap   |====================            |
    2550.151     1237     996.1       46    SwPowerCap   |====================            |
    2601.011     1222     995.9       46    SwPowerCap   |====================            |
    2651.957     1222     995.9       46    SwPowerCap   |====================            |
    2702.723     1177     996.5       46    SwPowerCap   |===================             |
    2753.532     1177     996.5       46    SwPowerCap   |===================             |
    2804.354     1222     994.9       46    SwPowerCap   |====================            |
    2855.113     1222     994.9       46    SwPowerCap   |====================            |
    2907.026     1237     994.5       46    SwPowerCap   |====================            |
    2957.800     1200     994.5       46    SwPowerCap   |====================            |
    3008.615     1200     994.6       46    SwPowerCap   |====================            |
    3059.473     1222     994.1       46    SwPowerCap   |====================            |
    3110.270     1222     994.1       46    SwPowerCap   |====================            |
    3163.171     1222     994.4       46    SwPowerCap   |====================            |
    3214.039     1222     994.4       46    SwPowerCap   |====================            |
    3264.891     1177     993.8       46    SwPowerCap   |===================             |
    3315.643     1177     993.8       46    SwPowerCap   |===================             |
    3366.443     1200     994.5       46    SwPowerCap   |====================            |
    3417.256     1200     994.5       46    SwPowerCap   |====================            |
    3468.064     1200     994.3       46    SwPowerCap   |====================            |
    3518.837     1200     994.3       46    SwPowerCap   |====================            |
    3569.643     1200     994.6       46    SwPowerCap   |====================            |
    3620.451     1200     994.6       46    SwPowerCap   |====================            |
    3671.284     1237     993.8       46    SwPowerCap   |====================            |
    3721.933     1237     993.8       46    SwPowerCap   |====================            |
    3772.647     1222     994.3       46    SwPowerCap   |====================            |
    3824.441     1222     994.3       46    SwPowerCap   |====================            |
    3875.192     1200     994.5       46    SwPowerCap   |====================            |
    3926.134     1200     994.5       46    SwPowerCap   |====================            |
    3976.975     1237     994.1       46    SwPowerCap   |====================            |
Average Runtime: 1668.55 us
Average Throughput: 5271.69 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3970.665 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3956 J (avg 996.4 W over window)
SM Clock: avg 1209.0 MHz sd 163.0 MHz min 1035 MHz max 1965 MHz
Power: avg 891.6 W min 254.476 W max 1032.42 W
Temp: avg 45.0 C min 32 C max 46 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.154     1965     254.5       32          none   |================================|
      51.905     1965     271.2       40          none   |================================|
     102.775     1965     271.2       40          none   |================================|
     153.430     1515     377.8       44    SwPowerCap   |=========================       |
     204.223     1515     377.8       44    SwPowerCap   |=========================       |
     254.869     1260     452.0       43    SwPowerCap   |=====================           |
     305.711     1260     452.0       43    SwPowerCap   |=====================           |
     356.357     1185     533.5       44    SwPowerCap   |===================             |
     407.223     1185     533.5       44    SwPowerCap   |===================             |
     457.893     1185     612.2       44    SwPowerCap   |===================             |
     508.775     1185     612.2       44    SwPowerCap   |===================             |
     559.483     1035     682.8       44    SwPowerCap   |=================               |
     610.435     1035     682.8       44    SwPowerCap   |=================               |
     661.075     1170     742.2       44    SwPowerCap   |===================             |
     712.034     1170     742.2       44    SwPowerCap   |===================             |
     762.684     1170     824.9       44    SwPowerCap   |===================             |
     817.723     1170     824.9       44    SwPowerCap   |===================             |
     868.523     1170     899.4       44    SwPowerCap   |===================             |
     919.596     1170     899.4       44    SwPowerCap   |===================             |
     970.524     1200     971.9       45    SwPowerCap   |====================            |
    1021.541     1200     971.9       45    SwPowerCap   |====================            |
    1072.295     1170    1032.4       45    SwPowerCap   |===================             |
    1123.295     1170    1032.4       45    SwPowerCap   |===================             |
    1174.075     1170    1006.5       45    SwPowerCap   |===================             |
    1225.076     1170    1006.5       45    SwPowerCap   |===================             |
    1275.832     1170     997.9       45    SwPowerCap   |===================             |
    1326.748     1170     997.9       45    SwPowerCap   |===================             |
    1377.502     1170     990.8       45    SwPowerCap   |===================             |
    1428.463     1170     990.8       45    SwPowerCap   |===================             |
    1479.194     1170     986.1       45    SwPowerCap   |===================             |
    1530.211     1170     986.1       45    SwPowerCap   |===================             |
    1580.980     1170     987.8       45    SwPowerCap   |===================             |
    1632.050     1170     987.8       45    SwPowerCap   |===================             |
    1682.839     1170     991.7       45    SwPowerCap   |===================             |
    1733.915     1170     991.7       45    SwPowerCap   |===================             |
    1784.664     1170     992.4       45    SwPowerCap   |===================             |
    1835.737     1170     992.4       45    SwPowerCap   |===================             |
    1886.511     1170     992.3       45    SwPowerCap   |===================             |
    1937.539     1170     992.5       46    SwPowerCap   |===================             |
    1988.299     1170     992.5       46    SwPowerCap   |===================             |
    2039.243     1170     989.5       46    SwPowerCap   |===================             |
    2090.024     1170     989.5       46    SwPowerCap   |===================             |
    2141.020     1170     989.4       46    SwPowerCap   |===================             |
    2191.773     1170     989.4       46    SwPowerCap   |===================             |
    2242.696     1170     989.5       46    SwPowerCap   |===================             |
    2293.457     1170     989.5       46    SwPowerCap   |===================             |
    2344.396     1170     989.8       46    SwPowerCap   |===================             |
    2395.135     1170     989.8       46    SwPowerCap   |===================             |
    2446.051     1170     989.9       46    SwPowerCap   |===================             |
    2496.824     1170     989.9       46    SwPowerCap   |===================             |
    2547.769     1155     989.9       46    SwPowerCap   |===================             |
    2598.537     1155     989.9       46    SwPowerCap   |===================             |
    2649.576     1170     989.6       46    SwPowerCap   |===================             |
    2700.333     1170     989.6       46    SwPowerCap   |===================             |
    2751.377     1170     989.6       46    SwPowerCap   |===================             |
    2802.135     1170     989.6       46    SwPowerCap   |===================             |
    2852.200     1170     989.4       46    SwPowerCap   |===================             |
    2903.006     1170     989.4       46    SwPowerCap   |===================             |
    2953.194     1170     989.6       46    SwPowerCap   |===================             |
    3003.977     1170     989.6       46    SwPowerCap   |===================             |
    3054.995     1170     989.8       46    SwPowerCap   |===================             |
    3105.754     1170     989.8       46    SwPowerCap   |===================             |
    3156.696     1170     989.5       46    SwPowerCap   |===================             |
    3207.458     1170     989.5       46    SwPowerCap   |===================             |
    3258.206     1170     989.4       46    SwPowerCap   |===================             |
    3308.995     1170     989.4       46    SwPowerCap   |===================             |
    3359.870     1170     989.6       46    SwPowerCap   |===================             |
    3410.668     1170     989.6       46    SwPowerCap   |===================             |
    3461.551     1170     989.7       46    SwPowerCap   |===================             |
    3512.418     1170     989.7       46    SwPowerCap   |===================             |
    3563.303     1170     989.8       46    SwPowerCap   |===================             |
    3614.195     1170     989.8       46    SwPowerCap   |===================             |
    3665.073     1162     989.9       46    SwPowerCap   |===================             |
    3715.996     1162     989.9       46    SwPowerCap   |===================             |
    3766.926     1162     989.7       46    SwPowerCap   |===================             |
    3817.894     1162     989.7       46    SwPowerCap   |===================             |
    3868.804     1170     990.1       46    SwPowerCap   |===================             |
    3919.709     1170     990.1       46    SwPowerCap   |===================             |
Average Runtime: 1659.21 us
Average Throughput: 5301.37 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4113.183 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4063 J (avg 988.0 W over window)
SM Clock: avg 1142.2 MHz sd 162.5 MHz min 1087 MHz max 1965 MHz
Power: avg 890.3 W min 255.468 W max 1015.44 W
Temp: avg 47.6 C min 33 C max 50 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.139     1965     280.3       33          none   |================================|
      51.123     1965     255.5       39          none   |================================|
     101.886     1965     255.5       39          none   |================================|
     152.728     1147     345.5       39    SwPowerCap   |===================             |
     203.525     1147     345.5       39    SwPowerCap   |===================             |
     254.360     1162     423.0       42    SwPowerCap   |===================             |
     305.185     1162     423.0       42    SwPowerCap   |===================             |
     356.013     1170     505.8       45    SwPowerCap   |===================             |
     406.778     1170     505.8       45    SwPowerCap   |===================             |
     457.598     1155     579.3       46    SwPowerCap   |===================             |
     508.378     1155     579.3       46    SwPowerCap   |===================             |
     559.181     1155     660.2       47    SwPowerCap   |===================             |
     610.019     1155     660.2       47    SwPowerCap   |===================             |
     660.847     1087     717.4       47    SwPowerCap   |==================              |
     711.651     1087     717.4       47    SwPowerCap   |==================              |
     762.480     1087     799.9       47    SwPowerCap   |==================              |
     813.250     1087     799.9       47    SwPowerCap   |==================              |
     864.030     1102     873.5       47    SwPowerCap   |==================              |
     914.803     1102     873.5       47    SwPowerCap   |==================              |
     965.441     1102     947.5       48    SwPowerCap   |==================              |
    1016.122     1102     947.5       48    SwPowerCap   |==================              |
    1066.968     1110    1015.4       48    SwPowerCap   |==================              |
    1117.639     1110    1015.4       48    SwPowerCap   |==================              |
    1168.487     1110    1001.5       48    SwPowerCap   |==================              |
    1219.124     1110    1001.5       48    SwPowerCap   |==================              |
    1270.107     1110     999.3       48    SwPowerCap   |==================              |
    1320.724     1095     999.3       48    SwPowerCap   |==================              |
    1371.714     1095     994.6       48    SwPowerCap   |==================              |
    1422.406     1102     991.0       48    SwPowerCap   |==================              |
    1473.451     1102     991.0       48    SwPowerCap   |==================              |
    1524.088     1110     987.4       48    SwPowerCap   |==================              |
    1575.123     1110     987.4       48    SwPowerCap   |==================              |
    1625.775     1095     989.9       48    SwPowerCap   |==================              |
    1676.742     1095     989.9       48    SwPowerCap   |==================              |
    1727.340     1110     991.6       49    SwPowerCap   |==================              |
    1778.247     1110     991.6       49    SwPowerCap   |==================              |
    1828.871     1110     992.5       49    SwPowerCap   |==================              |
    1879.746     1110     992.5       49    SwPowerCap   |==================              |
    1930.397     1102     992.4       49    SwPowerCap   |==================              |
    1981.278     1102     992.4       49    SwPowerCap   |==================              |
    2031.907     1102     992.2       49    SwPowerCap   |==================              |
    2082.733     1102     992.2       49    SwPowerCap   |==================              |
    2133.395     1117     992.5       49    SwPowerCap   |==================              |
    2184.253     1117     992.5       49    SwPowerCap   |==================              |
    2234.908     1102     992.1       49    SwPowerCap   |==================              |
    2285.880     1102     992.1       49    SwPowerCap   |==================              |
    2336.481     1110     992.2       49    SwPowerCap   |==================              |
    2387.395     1110     992.2       49    SwPowerCap   |==================              |
    2438.053     1110     992.7       49    SwPowerCap   |==================              |
    2489.019     1110     992.7       49    SwPowerCap   |==================              |
    2539.674     1110     992.8       49    SwPowerCap   |==================              |
    2590.628     1110     992.8       49    SwPowerCap   |==================              |
    2641.274     1102     993.3       49    SwPowerCap   |==================              |
    2692.112     1102     993.3       49    SwPowerCap   |==================              |
    2742.801     1110     993.4       49    SwPowerCap   |==================              |
    2793.728     1110     993.4       49    SwPowerCap   |==================              |
    2844.399     1095     993.2       49    SwPowerCap   |==================              |
    2895.211     1095     993.2       49    SwPowerCap   |==================              |
    2945.879     1110     993.4       49    SwPowerCap   |==================              |
    2996.574     1110     993.4       49    SwPowerCap   |==================              |
    3047.338     1102     993.5       49    SwPowerCap   |==================              |
    3098.073     1102     993.5       49    SwPowerCap   |==================              |
    3148.844     1095     993.3       49    SwPowerCap   |==================              |
    3199.695     1095     993.3       49    SwPowerCap   |==================              |
    3250.513     1102     993.2       49    SwPowerCap   |==================              |
    3301.358     1102     993.2       49    SwPowerCap   |==================              |
    3352.136     1102     993.1       49    SwPowerCap   |==================              |
    3402.965     1102     993.1       49    SwPowerCap   |==================              |
    3453.723     1102     993.0       49    SwPowerCap   |==================              |
    3504.537     1102     993.0       49    SwPowerCap   |==================              |
    3555.380     1102     992.6       49    SwPowerCap   |==================              |
    3606.179     1102     992.6       49    SwPowerCap   |==================              |
    3656.939     1110     992.3       49    SwPowerCap   |==================              |
    3707.797     1110     992.3       49    SwPowerCap   |==================              |
    3758.525     1102     992.4       49    SwPowerCap   |==================              |
    3809.340     1102     992.4       49    SwPowerCap   |==================              |
    3860.084     1102     992.4       50    SwPowerCap   |==================              |
    3910.850     1102     992.4       50    SwPowerCap   |==================              |
    3961.542     1110     992.1       50    SwPowerCap   |==================              |
    4012.233     1110     992.1       50    SwPowerCap   |==================              |
    4062.946     1095     992.5       50    SwPowerCap   |==================              |
Average Runtime: 1725.16 us
Average Throughput: 5098.71 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4024.748 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3944 J (avg 980.1 W over window)
SM Clock: avg 1255.7 MHz sd 170.3 MHz min 1080 MHz max 1965 MHz
Power: avg 890.3 W min 271.969 W max 1005.66 W
Temp: avg 58.9 C min 45 C max 61 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.111     1965     272.0       45          none   |================================|
      50.868     1965     272.0       45          none   |================================|
     101.878     1965     348.3       51          none   |================================|
     152.613     1965     348.3       51          none   |================================|
     203.620     1282     424.3       55    SwPowerCap   |=====================           |
     254.378     1282     424.3       55    SwPowerCap   |=====================           |
     305.278     1282     487.4       56    SwPowerCap   |=====================           |
     356.134     1282     487.4       56    SwPowerCap   |=====================           |
     407.151     1267     577.6       58    SwPowerCap   |=====================           |
     457.932     1267     577.6       58    SwPowerCap   |=====================           |
     508.868     1080     648.3       58    SwPowerCap   |==================              |
     559.638     1080     648.3       58    SwPowerCap   |==================              |
     610.526     1177     717.7       58    SwPowerCap   |===================             |
     661.303     1177     717.7       58    SwPowerCap   |===================             |
     712.338     1185     787.5       58    SwPowerCap   |===================             |
     767.128     1185     787.5       58    SwPowerCap   |===================             |
     818.080     1237     859.1       58    SwPowerCap   |====================            |
     868.747     1237     859.1       58    SwPowerCap   |====================            |
     919.690     1215     932.0       59    SwPowerCap   |====================            |
     970.348     1215     932.0       59    SwPowerCap   |====================            |
    1021.270     1215     988.8       59    SwPowerCap   |====================            |
    1073.989     1215     988.8       59    SwPowerCap   |====================            |
    1125.075     1185    1005.7       59    SwPowerCap   |===================             |
    1175.804     1185    1005.7       59    SwPowerCap   |===================             |
    1226.802     1200     999.3       59    SwPowerCap   |====================            |
    1277.558     1200     999.3       59    SwPowerCap   |====================            |
    1327.602     1237     994.4       59    SwPowerCap   |====================            |
    1378.310     1237     994.4       59    SwPowerCap   |====================            |
    1429.182     1215     990.9       60    SwPowerCap   |====================            |
    1479.888     1215     990.9       60    SwPowerCap   |====================            |
    1530.807     1245     990.4       59    SwPowerCap   |====================            |
    1581.517     1245     990.4       59    SwPowerCap   |====================            |
    1632.379     1215     993.2       60    SwPowerCap   |====================            |
    1683.060     1200     993.2       60    SwPowerCap   |====================            |
    1733.992     1200     993.7       60    SwPowerCap   |====================            |
    1784.717     1237     993.7       60    SwPowerCap   |====================            |
    1835.739     1237     993.5       60    SwPowerCap   |====================            |
    1886.445     1215     993.1       60    SwPowerCap   |====================            |
    1937.442     1215     993.1       60    SwPowerCap   |====================            |
    1988.136     1215     992.7       60    SwPowerCap   |====================            |
    2039.143     1215     992.7       60    SwPowerCap   |====================            |
    2089.857     1215     990.7       60    SwPowerCap   |====================            |
    2140.823     1215     990.7       60    SwPowerCap   |====================            |
    2191.532     1207     990.1       60    SwPowerCap   |====================            |
    2242.456     1207     990.1       60    SwPowerCap   |====================            |
    2293.197     1237     989.6       60    SwPowerCap   |====================            |
    2344.204     1237     989.6       60    SwPowerCap   |====================            |
    2394.940     1215     990.6       60    SwPowerCap   |====================            |
    2445.821     1215     990.6       60    SwPowerCap   |====================            |
    2496.543     1237     990.4       60    SwPowerCap   |====================            |
    2547.366     1237     990.4       60    SwPowerCap   |====================            |
    2598.131     1215     990.1       60    SwPowerCap   |====================            |
    2686.431     1215     990.7       60    SwPowerCap   |====================            |
    2741.614     1215     990.7       60    SwPowerCap   |====================            |
    2792.365     1215     991.3       60    SwPowerCap   |====================            |
    2843.417     1215     991.3       60    SwPowerCap   |====================            |
    2919.742     1185     991.9       60    SwPowerCap   |===================             |
    2976.642     1185     991.9       60    SwPowerCap   |===================             |
    3098.495     1215     991.4       60    SwPowerCap   |====================            |
    3149.482     1215     991.4       60    SwPowerCap   |====================            |
    3209.544     1215     991.4       60    SwPowerCap   |====================            |
    3260.315     1215     991.4       60    SwPowerCap   |====================            |
    3311.236     1215     991.8       60    SwPowerCap   |====================            |
    3361.999     1215     991.8       60    SwPowerCap   |====================            |
    3412.937     1215     991.2       61    SwPowerCap   |====================            |
    3463.701     1215     991.2       61    SwPowerCap   |====================            |
    3514.699     1185     990.8       61    SwPowerCap   |===================             |
    3565.471     1185     990.8       61    SwPowerCap   |===================             |
    3616.420     1215     990.2       61    SwPowerCap   |====================            |
    3667.187     1215     990.2       61    SwPowerCap   |====================            |
    3718.239     1215     990.1       61    SwPowerCap   |====================            |
    3769.012     1215     990.1       61    SwPowerCap   |====================            |
    3820.074     1237     990.0       61    SwPowerCap   |====================            |
    3870.801     1237     990.0       61    SwPowerCap   |====================            |
    3921.874     1245     989.3       61    SwPowerCap   |====================            |
    3973.633     1245     989.3       61    SwPowerCap   |====================            |
Average Runtime: 1671.89 us
Average Throughput: 5261.16 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3924.054 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3878 J (avg 988.5 W over window)
SM Clock: avg 1278.5 MHz sd 115.6 MHz min 1185 MHz max 1965 MHz
Power: avg 888.5 W min 254.138 W max 1013.32 W
Temp: avg 46.7 C min 33 C max 49 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.103     1965     254.1       33          none   |================================|
      50.955     1965     254.1       33          none   |================================|
     101.828     1365     305.9       40          none   |======================          |
     152.766     1365     305.9       40          none   |======================          |
     203.636     1275     387.7       42    SwPowerCap   |=====================           |
     254.552     1275     387.7       42    SwPowerCap   |=====================           |
     305.476     1320     463.4       44    SwPowerCap   |=====================           |
     356.403     1320     463.4       44    SwPowerCap   |=====================           |
     407.296     1290     538.7       45    SwPowerCap   |=====================           |
     458.156     1290     538.7       45    SwPowerCap   |=====================           |
     509.013     1290     617.7       45    SwPowerCap   |=====================           |
     559.813     1185     691.2       45    SwPowerCap   |===================             |
     610.575     1185     691.2       46    SwPowerCap   |===================             |
     661.393     1237     753.2       46    SwPowerCap   |====================            |
     712.148     1237     753.2       46    SwPowerCap   |====================            |
     763.079     1237     824.7       46    SwPowerCap   |====================            |
     813.934     1237     824.7       46    SwPowerCap   |====================            |
     864.864     1237     908.9       46    SwPowerCap   |====================            |
     919.981     1237     908.9       46    SwPowerCap   |====================            |
     970.827     1282     983.8       47    SwPowerCap   |=====================           |
    1021.582     1282     983.8       47    SwPowerCap   |=====================           |
    1074.498     1252    1013.3       47    SwPowerCap   |====================            |
    1125.422     1252    1013.3       47    SwPowerCap   |====================            |
    1176.195     1267    1002.9       47    SwPowerCap   |=====================           |
    1227.138     1267    1002.9       47    SwPowerCap   |=====================           |
    1277.921     1237    1000.3       47    SwPowerCap   |====================            |
    1328.927     1237    1000.3       47    SwPowerCap   |====================            |
    1379.701     1252     993.9       47    SwPowerCap   |====================            |
    1430.752     1252     993.9       47    SwPowerCap   |====================            |
    1481.507     1267     988.6       47    SwPowerCap   |=====================           |
    1532.392     1267     988.6       47    SwPowerCap   |=====================           |
    1583.147     1222     990.3       48    SwPowerCap   |====================            |
    1634.021     1222     990.3       48    SwPowerCap   |====================            |
    1684.768     1282     990.9       48    SwPowerCap   |=====================           |
    1735.648     1282     990.9       48    SwPowerCap   |=====================           |
    1787.393     1267     992.1       48    SwPowerCap   |=====================           |
    1838.311     1267     992.1       48    SwPowerCap   |=====================           |
    1889.081     1252     991.5       48    SwPowerCap   |====================            |
    1939.227     1252     991.5       48    SwPowerCap   |====================            |
    1990.020     1237     991.3       48    SwPowerCap   |====================            |
    2040.081     1237     991.3       48    SwPowerCap   |====================            |
    2090.852     1237     992.0       48    SwPowerCap   |====================            |
    2140.915     1237     992.0       48    SwPowerCap   |====================            |
    2191.675     1252     992.1       48    SwPowerCap   |====================            |
    2242.704     1252     992.1       48    SwPowerCap   |====================            |
    2293.486     1237     991.1       48    SwPowerCap   |====================            |
    2344.563     1237     991.1       48    SwPowerCap   |====================            |
    2395.338     1252     991.6       48    SwPowerCap   |====================            |
    2446.362     1252     991.6       48    SwPowerCap   |====================            |
    2497.126     1237     992.3       48    SwPowerCap   |====================            |
    2548.059     1237     992.3       48    SwPowerCap   |====================            |
    2598.820     1282     988.8       48    SwPowerCap   |=====================           |
    2649.707     1282     988.8       48    SwPowerCap   |=====================           |
    2700.449     1282     990.0       48    SwPowerCap   |=====================           |
    2751.379     1282     990.0       48    SwPowerCap   |=====================           |
    2802.138     1267     990.6       48    SwPowerCap   |=====================           |
    2853.066     1267     990.6       48    SwPowerCap   |=====================           |
    2903.841     1237     991.0       48    SwPowerCap   |====================            |
    2954.800     1237     991.0       48    SwPowerCap   |====================            |
    3005.572     1267     991.4       48    SwPowerCap   |=====================           |
    3056.611     1267     991.4       48    SwPowerCap   |=====================           |
    3107.382     1267     989.2       48    SwPowerCap   |=====================           |
    3157.426     1267     989.2       48    SwPowerCap   |=====================           |
    3208.007     1267     988.7       48    SwPowerCap   |=====================           |
    3258.969     1275     988.7       48    SwPowerCap   |=====================           |
    3309.607     1275     989.4       48    SwPowerCap   |=====================           |
    3360.618     1267     989.4       48    SwPowerCap   |=====================           |
    3411.179     1267     989.8       48    SwPowerCap   |=====================           |
    3463.054     1267     989.8       48    SwPowerCap   |=====================           |
    3514.869     1267     989.8       48    SwPowerCap   |=====================           |
    3565.844     1252     992.3       49    SwPowerCap   |====================            |
    3616.659     1252     992.3       49    SwPowerCap   |====================            |
    3667.583     1252     991.8       48    SwPowerCap   |====================            |
    3719.317     1252     991.8       48    SwPowerCap   |====================            |
    3771.263     1260     990.2       49    SwPowerCap   |=====================           |
    3822.019     1260     990.2       49    SwPowerCap   |=====================           |
    3873.074     1252     989.6       49    SwPowerCap   |====================            |
Average Runtime: 1638.61 us
Average Throughput: 5368.03 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3820.321 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3760 J (avg 984.3 W over window)
SM Clock: avg 1337.3 MHz sd 133.6 MHz min 1215 MHz max 1965 MHz
Power: avg 889.4 W min 253.356 W max 1010.24 W
Temp: avg 45.8 C min 32 C max 48 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.220     1965     253.4       32          none   |================================|
      54.066     1965     253.4       32          none   |================================|
     105.027     1815     324.2       39          none   |==============================  |
     155.935     1815     324.2       39          none   |==============================  |
     206.924     1320     401.2       41    SwPowerCap   |=====================           |
     257.821     1320     401.2       41    SwPowerCap   |=====================           |
     308.641     1342     480.3       43    SwPowerCap   |======================          |
     359.574     1342     480.3       43    SwPowerCap   |======================          |
     410.352     1335     551.7       44    SwPowerCap   |======================          |
     461.269     1335     551.7       44    SwPowerCap   |======================          |
     512.145     1335     636.6       45    SwPowerCap   |======================          |
     563.063     1335     636.6       45    SwPowerCap   |======================          |
     614.011     1215     706.5       44    SwPowerCap   |====================            |
     664.906     1215     706.5       44    SwPowerCap   |====================            |
     715.820     1297     768.4       45    SwPowerCap   |=====================           |
     766.735     1297     768.4       45    SwPowerCap   |=====================           |
     817.708     1297     841.5       45    SwPowerCap   |=====================           |
     868.514     1297     841.5       45    SwPowerCap   |=====================           |
     919.380     1305     927.8       46    SwPowerCap   |=====================           |
     970.293     1305     927.8       46    SwPowerCap   |=====================           |
    1021.187     1305    1000.8       46    SwPowerCap   |=====================           |
    1072.029     1305    1000.8       46    SwPowerCap   |=====================           |
    1123.001     1305    1010.2       46    SwPowerCap   |=====================           |
    1173.941     1320    1010.2       46    SwPowerCap   |=====================           |
    1224.856     1320    1003.0       46    SwPowerCap   |=====================           |
    1275.782     1305     999.5       46    SwPowerCap   |=====================           |
    1326.660     1305     999.5       46    SwPowerCap   |=====================           |
    1377.582     1312     994.6       46    SwPowerCap   |=====================           |
    1428.435     1312     994.6       46    SwPowerCap   |=====================           |
    1479.333     1320     990.5       46    SwPowerCap   |=====================           |
    1530.190     1320     990.5       46    SwPowerCap   |=====================           |
    1581.064     1305     994.8       47    SwPowerCap   |=====================           |
    1632.011     1305     994.8       47    SwPowerCap   |=====================           |
    1682.924     1305     997.3       47    SwPowerCap   |=====================           |
    1733.820     1305     997.3       47    SwPowerCap   |=====================           |
    1784.716     1305     997.3       47    SwPowerCap   |=====================           |
    1835.697     1305     997.3       47    SwPowerCap   |=====================           |
    1886.522     1305     997.0       47    SwPowerCap   |=====================           |
    1937.412     1305     997.0       47    SwPowerCap   |=====================           |
    1988.257     1297     997.2       47    SwPowerCap   |=====================           |
    2039.137     1297     997.2       47    SwPowerCap   |=====================           |
    2089.937     1312     998.2       47    SwPowerCap   |=====================           |
    2140.890     1312     998.2       47    SwPowerCap   |=====================           |
    2191.758     1297     998.9       47    SwPowerCap   |=====================           |
    2242.650     1297     998.9       47    SwPowerCap   |=====================           |
    2293.616     1297     998.1       47    SwPowerCap   |=====================           |
    2344.463     1297     998.1       47    SwPowerCap   |=====================           |
    2395.395     1297     998.3       47    SwPowerCap   |=====================           |
    2446.219     1297     998.3       47    SwPowerCap   |=====================           |
    2497.144     1297     998.2       47    SwPowerCap   |=====================           |
    2547.998     1297     998.2       47    SwPowerCap   |=====================           |
    2598.935     1305     998.9       47    SwPowerCap   |=====================           |
    2649.853     1305     998.9       47    SwPowerCap   |=====================           |
    2700.783     1320     999.0       47    SwPowerCap   |=====================           |
    2751.726     1320     999.0       47    SwPowerCap   |=====================           |
    2802.625     1305    1000.0       47    SwPowerCap   |=====================           |
    2853.622     1305    1000.0       47    SwPowerCap   |=====================           |
    2904.461     1305     999.9       47    SwPowerCap   |=====================           |
    2955.381     1305     999.9       47    SwPowerCap   |=====================           |
    3006.321     1305     999.4       47    SwPowerCap   |=====================           |
    3057.260     1305     999.4       47    SwPowerCap   |=====================           |
    3108.122     1305     998.8       47    SwPowerCap   |=====================           |
    3159.081     1305     998.8       47    SwPowerCap   |=====================           |
    3209.989     1305     998.6       48    SwPowerCap   |=====================           |
    3260.896     1305     998.6       48    SwPowerCap   |=====================           |
    3311.808     1305     998.7       48    SwPowerCap   |=====================           |
    3362.654     1305     998.7       48    SwPowerCap   |=====================           |
    3413.558     1305     999.3       48    SwPowerCap   |=====================           |
    3464.325     1305     999.3       48    SwPowerCap   |=====================           |
    3515.246     1320     998.9       48    SwPowerCap   |=====================           |
    3566.142     1320     998.9       48    SwPowerCap   |=====================           |
    3617.065     1305     998.6       48    SwPowerCap   |=====================           |
    3667.930     1305     998.6       48    SwPowerCap   |=====================           |
    3718.847     1305     998.1       48    SwPowerCap   |=====================           |
    3769.715     1305     998.1       48    SwPowerCap   |=====================           |
Average Runtime: 1579.52 us
Average Throughput: 5568.84 TFLOP/s
```

</details>

## 32768x32768x32768

<details>
<summary>10 runs</summary>

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
cuBLASLt M 32768 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4167.579 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4140 J (avg 993.4 W over window)
SM Clock: avg 1101.9 MHz sd 170.3 MHz min 1050 MHz max 1965 MHz
Power: avg 902.1 W min 260.042 W max 1013.31 W
Temp: avg 56.8 C min 43 C max 58 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.107     1965     260.0       43          none   |================================|
      51.334     1965     303.8       43          none   |================================|
     102.107     1965     303.8       52          none   |================================|
     152.909     1050     381.1       53    SwPowerCap   |=================               |
     228.136     1050     381.1       53    SwPowerCap   |=================               |
     278.711     1102     460.0       53    SwPowerCap   |==================              |
     329.503     1102     460.0       53    SwPowerCap   |==================              |
     380.097     1072     536.0       55    SwPowerCap   |=================               |
     430.843     1072     536.0       55    SwPowerCap   |=================               |
     481.493     1140     608.4       56    SwPowerCap   |===================             |
     532.213     1140     608.4       56    SwPowerCap   |===================             |
     582.792     1140     691.8       56    SwPowerCap   |===================             |
     633.613     1140     691.8       56    SwPowerCap   |===================             |
     684.276     1050     751.6       56    SwPowerCap   |=================               |
     735.084     1050     751.6       56    SwPowerCap   |=================               |
     785.736     1065     833.9       56    SwPowerCap   |=================               |
     836.478     1065     833.9       56    SwPowerCap   |=================               |
     887.054     1057     907.5       57    SwPowerCap   |=================               |
     937.745     1057     907.5       57    SwPowerCap   |=================               |
     988.400     1065     969.0       57    SwPowerCap   |=================               |
    1039.119     1065     969.0       57    SwPowerCap   |=================               |
    1089.783     1080    1013.3       57    SwPowerCap   |==================              |
    1146.609     1080    1013.3       57    SwPowerCap   |==================              |
    1197.370     1065    1010.9       57    SwPowerCap   |=================               |
    1248.202     1065    1010.9       57    SwPowerCap   |=================               |
    1298.972     1065    1005.9       57    SwPowerCap   |=================               |
    1349.789     1065    1005.9       57    SwPowerCap   |=================               |
    1400.544     1065    1002.3       57    SwPowerCap   |=================               |
    1451.462     1065    1002.3       57    SwPowerCap   |=================               |
    1502.223     1065     997.4       57    SwPowerCap   |=================               |
    1553.019     1050     993.7       57    SwPowerCap   |=================               |
    1603.744     1050     993.7       57    SwPowerCap   |=================               |
    1654.528     1065     997.5       57    SwPowerCap   |=================               |
    1705.290     1065     997.5       57    SwPowerCap   |=================               |
    1756.155     1057     998.5       57    SwPowerCap   |=================               |
    1813.028     1057     998.5       57    SwPowerCap   |=================               |
    1864.777     1057     998.6       58    SwPowerCap   |=================               |
    1916.537     1057     998.6       58    SwPowerCap   |=================               |
    1967.270     1080     997.9       58    SwPowerCap   |==================              |
    2018.054     1080     997.9       58    SwPowerCap   |==================              |
    2068.862     1057     997.5       58    SwPowerCap   |=================               |
    2119.643     1057     997.5       58    SwPowerCap   |=================               |
    2170.584     1057     997.3       58    SwPowerCap   |=================               |
    2221.519     1057     997.3       58    SwPowerCap   |=================               |
    2272.494     1080     997.4       58    SwPowerCap   |==================              |
    2323.259     1080     997.4       58    SwPowerCap   |==================              |
    2374.158     1057     997.5       58    SwPowerCap   |=================               |
    2424.932     1057     997.5       58    SwPowerCap   |=================               |
    2475.899     1065     997.3       58    SwPowerCap   |=================               |
    2526.677     1065     997.3       58    SwPowerCap   |=================               |
    2577.580     1057     997.2       58    SwPowerCap   |=================               |
    2628.296     1057     997.2       58    SwPowerCap   |=================               |
    2679.242     1065     997.0       58    SwPowerCap   |=================               |
    2730.099     1065     997.0       58    SwPowerCap   |=================               |
    2781.062     1065     996.7       58    SwPowerCap   |=================               |
    2832.845     1065     996.7       58    SwPowerCap   |=================               |
    2883.763     1057     997.1       58    SwPowerCap   |=================               |
    2934.533     1057     997.1       58    SwPowerCap   |=================               |
    2985.265     1065     997.2       58    SwPowerCap   |=================               |
    3036.055     1065     997.2       58    SwPowerCap   |=================               |
    3086.945     1065     997.2       58    SwPowerCap   |=================               |
    3141.847     1065     997.2       58    SwPowerCap   |=================               |
    3192.725     1072     997.1       58    SwPowerCap   |=================               |
    3243.604     1072     997.1       58    SwPowerCap   |=================               |
    3294.308     1057     997.0       58    SwPowerCap   |=================               |
    3345.160     1057     997.0       58    SwPowerCap   |=================               |
    3395.857     1080     996.9       58    SwPowerCap   |==================              |
    3446.695     1080     996.9       58    SwPowerCap   |==================              |
    3497.471     1065     997.3       58    SwPowerCap   |=================               |
    3548.303     1065     997.3       58    SwPowerCap   |=================               |
    3598.945     1080     997.6       58    SwPowerCap   |==================              |
    3649.782     1080     997.6       58    SwPowerCap   |==================              |
    3700.484     1057     997.8       58    SwPowerCap   |=================               |
    3751.316     1057     997.8       58    SwPowerCap   |=================               |
    3806.144     1057     998.0       58    SwPowerCap   |=================               |
    3858.015     1065     997.7       58    SwPowerCap   |=================               |
    3909.785     1065     997.7       58    SwPowerCap   |=================               |
    3960.569     1072     997.4       58    SwPowerCap   |=================               |
    4011.317     1072     997.4       58    SwPowerCap   |=================               |
    4066.135     1057     997.8       58    SwPowerCap   |=================               |
    4116.766     1057     997.8       58    SwPowerCap   |=================               |
Average Runtime: 13906.7 us
Average Throughput: 5060.06 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
cuBLASLt M 32768 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4077.244 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4076 J (avg 999.8 W over window)
SM Clock: avg 1135.7 MHz sd 165.2 MHz min 1020 MHz max 1965 MHz
Power: avg 892.7 W min 266.083 W max 1015.39 W
Temp: avg 45.0 C min 31 C max 47 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.170     1965     271.2       31          none   |================================|
      52.072     1965     266.1       39          none   |================================|
     103.001     1965     266.1       39          none   |================================|
     153.734     1110     353.5       40    SwPowerCap   |==================              |
     204.689     1110     353.5       40    SwPowerCap   |==================              |
     255.434     1147     433.4       42    SwPowerCap   |===================             |
     306.397     1147     433.4       42    SwPowerCap   |===================             |
     357.151     1170     512.1       43    SwPowerCap   |===================             |
     408.181     1170     512.1       43    SwPowerCap   |===================             |
     458.927     1170     593.0       44    SwPowerCap   |===================             |
     509.879     1170     593.0       44    SwPowerCap   |===================             |
     560.593     1020     661.7       43    SwPowerCap   |=================               |
     611.408     1020     661.7       43    SwPowerCap   |=================               |
     662.119     1095     734.9       44    SwPowerCap   |==================              |
     712.982     1095     734.9       44    SwPowerCap   |==================              |
     763.647     1095     809.4       44    SwPowerCap   |==================              |
     814.420     1095     809.4       44    SwPowerCap   |==================              |
     865.166     1117     884.7       45    SwPowerCap   |==================              |
     915.862     1117     884.7       45    SwPowerCap   |==================              |
     969.835     1117     960.2       45    SwPowerCap   |==================              |
    1020.612     1117     960.2       45    SwPowerCap   |==================              |
    1071.494     1110    1015.4       45    SwPowerCap   |==================              |
    1122.366     1110    1015.4       45    SwPowerCap   |==================              |
    1173.219     1102    1003.8       45    SwPowerCap   |==================              |
    1224.030     1102    1003.8       45    SwPowerCap   |==================              |
    1274.783     1110    1000.7       45    SwPowerCap   |==================              |
    1325.531     1117    1000.7       45    SwPowerCap   |==================              |
    1376.276     1117     994.3       45    SwPowerCap   |==================              |
    1426.975     1110     989.5       45    SwPowerCap   |==================              |
    1477.705     1110     989.5       46    SwPowerCap   |==================              |
    1528.535     1102     992.6       46    SwPowerCap   |==================              |
    1579.206     1102     992.6       46    SwPowerCap   |==================              |
    1630.002     1110     995.3       46    SwPowerCap   |==================              |
    1681.770     1110     995.3       46    SwPowerCap   |==================              |
    1733.575     1102     995.8       46    SwPowerCap   |==================              |
    1784.345     1102     995.8       46    SwPowerCap   |==================              |
    1835.113     1095     995.6       46    SwPowerCap   |==================              |
    1885.956     1095     995.6       46    SwPowerCap   |==================              |
    1936.667     1102     994.8       46    SwPowerCap   |==================              |
    1987.697     1102     994.8       46    SwPowerCap   |==================              |
    2038.543     1095     994.5       46    SwPowerCap   |==================              |
    2089.418     1095     994.5       46    SwPowerCap   |==================              |
    2140.370     1102     994.7       46    SwPowerCap   |==================              |
    2191.313     1102     994.7       46    SwPowerCap   |==================              |
    2242.180     1087     994.9       46    SwPowerCap   |==================              |
    2293.046     1087     994.9       46    SwPowerCap   |==================              |
    2344.030     1095     995.1       46    SwPowerCap   |==================              |
    2394.819     1095     995.1       46    SwPowerCap   |==================              |
    2445.572     1102     995.1       46    SwPowerCap   |==================              |
    2496.329     1102     995.1       46    SwPowerCap   |==================              |
    2547.227     1095     995.1       46    SwPowerCap   |==================              |
    2598.021     1095     995.1       46    SwPowerCap   |==================              |
    2648.986     1095     995.1       46    SwPowerCap   |==================              |
    2699.832     1095     995.1       46    SwPowerCap   |==================              |
    2750.698     1095     994.5       46    SwPowerCap   |==================              |
    2801.617     1095     994.5       46    SwPowerCap   |==================              |
    2852.407     1102     994.3       46    SwPowerCap   |==================              |
    2903.295     1102     994.3       46    SwPowerCap   |==================              |
    2955.054     1102     994.3       46    SwPowerCap   |==================              |
    3005.924     1102     994.3       46    SwPowerCap   |==================              |
    3056.624     1095     993.9       46    SwPowerCap   |==================              |
    3107.432     1095     993.9       46    SwPowerCap   |==================              |
    3158.276     1095     993.8       46    SwPowerCap   |==================              |
    3209.028     1095     993.8       46    SwPowerCap   |==================              |
    3259.812     1095     993.6       46    SwPowerCap   |==================              |
    3310.630     1095     993.6       46    SwPowerCap   |==================              |
    3361.447     1095     994.0       46    SwPowerCap   |==================              |
    3412.255     1095     994.0       46    SwPowerCap   |==================              |
    3463.050     1095     993.6       46    SwPowerCap   |==================              |
    3515.802     1095     993.6       46    SwPowerCap   |==================              |
    3566.681     1102     993.3       46    SwPowerCap   |==================              |
    3617.412     1102     993.3       46    SwPowerCap   |==================              |
    3668.281     1095     992.8       46    SwPowerCap   |==================              |
    3719.057     1095     992.8       46    SwPowerCap   |==================              |
    3772.903     1102     992.9       47    SwPowerCap   |==================              |
    3823.650     1102     992.9       47    SwPowerCap   |==================              |
    3874.347     1095     992.8       46    SwPowerCap   |==================              |
    3925.120     1095     992.8       46    SwPowerCap   |==================              |
    3975.824     1095     992.7       47    SwPowerCap   |==================              |
    4026.571     1095     992.7       47    SwPowerCap   |==================              |
Average Runtime: 13613 us
Average Throughput: 5169.22 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
cuBLASLt M 32768 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4086.229 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4035 J (avg 987.6 W over window)
SM Clock: avg 1138.9 MHz sd 164.3 MHz min 1050 MHz max 1965 MHz
Power: avg 894.5 W min 252.207 W max 1008.42 W
Temp: avg 45.8 C min 32 C max 47 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.106     1965     252.2       32          none   |================================|
      51.155     1965     252.2       32          none   |================================|
     102.110     1965     294.8       42          none   |================================|
     153.047     1057     294.8       42          none   |=================               |
     203.977     1057     383.9       41    SwPowerCap   |=================               |
     255.866     1147     460.6       41    SwPowerCap   |===================             |
     306.759     1147     460.6       43    SwPowerCap   |===================             |
     357.692     1170     535.2       44    SwPowerCap   |===================             |
     408.549     1170     535.2       44    SwPowerCap   |===================             |
     468.615     1050     613.4       44    SwPowerCap   |=================               |
     521.351     1050     613.4       44    SwPowerCap   |=================               |
     572.211     1065     681.9       45    SwPowerCap   |=================               |
     623.019     1065     681.9       45    SwPowerCap   |=================               |
     673.883     1080     745.6       45    SwPowerCap   |==================              |
     724.729     1080     745.6       45    SwPowerCap   |==================              |
     775.545     1080     829.6       45    SwPowerCap   |==================              |
     826.413     1080     829.6       45    SwPowerCap   |==================              |
     877.245     1095     892.6       46    SwPowerCap   |==================              |
     928.115     1095     892.6       46    SwPowerCap   |==================              |
     978.886     1110     978.1       46    SwPowerCap   |==================              |
    1029.794     1110     978.1       46    SwPowerCap   |==================              |
    1080.620     1110    1008.4       46    SwPowerCap   |==================              |
    1131.495     1110    1008.4       46    SwPowerCap   |==================              |
    1182.363     1110     996.2       46    SwPowerCap   |==================              |
    1233.225     1110     996.2       46    SwPowerCap   |==================              |
    1284.097     1110     996.3       46    SwPowerCap   |==================              |
    1334.936     1110     996.3       46    SwPowerCap   |==================              |
    1385.763     1125     990.4       46    SwPowerCap   |==================              |
    1436.546     1125     990.4       46    SwPowerCap   |==================              |
    1487.412     1110     988.6       46    SwPowerCap   |==================              |
    1538.164     1110     988.6       46    SwPowerCap   |==================              |
    1588.999     1110     991.9       46    SwPowerCap   |==================              |
    1639.762     1110     991.9       46    SwPowerCap   |==================              |
    1690.593     1087     993.0       46    SwPowerCap   |==================              |
    1741.435     1087     993.0       46    SwPowerCap   |==================              |
    1792.227     1125     994.1       47    SwPowerCap   |==================              |
    1843.049     1125     994.1       47    SwPowerCap   |==================              |
    1893.873     1102     994.3       47    SwPowerCap   |==================              |
    1944.726     1102     994.3       47    SwPowerCap   |==================              |
    1995.441     1110     993.2       47    SwPowerCap   |==================              |
    2046.333     1110     993.2       47    SwPowerCap   |==================              |
    2097.061     1110     993.5       47    SwPowerCap   |==================              |
    2147.994     1110     993.5       47    SwPowerCap   |==================              |
    2198.684     1110     993.1       47    SwPowerCap   |==================              |
    2249.630     1110     993.1       47    SwPowerCap   |==================              |
    2300.339     1110     994.1       47    SwPowerCap   |==================              |
    2351.324     1110     994.1       47    SwPowerCap   |==================              |
    2402.041     1110     994.2       47    SwPowerCap   |==================              |
    2452.946     1110     994.2       47    SwPowerCap   |==================              |
    2507.762     1087     993.6       47    SwPowerCap   |==================              |
    2559.691     1110     993.9       47    SwPowerCap   |==================              |
    2610.574     1110     993.9       47    SwPowerCap   |==================              |
    2661.494     1110     993.7       47    SwPowerCap   |==================              |
    2712.401     1110     993.7       47    SwPowerCap   |==================              |
    2763.168     1110     992.9       47    SwPowerCap   |==================              |
    2814.061     1110     992.9       47    SwPowerCap   |==================              |
    2864.787     1102     992.1       47    SwPowerCap   |==================              |
    2915.743     1102     992.1       47    SwPowerCap   |==================              |
    2966.618     1110     992.4       47    SwPowerCap   |==================              |
    3017.573     1110     992.4       47    SwPowerCap   |==================              |
    3068.494     1110     992.3       47    SwPowerCap   |==================              |
    3119.461     1110     992.3       47    SwPowerCap   |==================              |
    3170.409     1125     992.5       47    SwPowerCap   |==================              |
    3221.373     1125     992.5       47    SwPowerCap   |==================              |
    3272.300     1110     992.4       47    SwPowerCap   |==================              |
    3323.255     1110     992.4       47    SwPowerCap   |==================              |
    3374.167     1110     992.0       47    SwPowerCap   |==================              |
    3425.040     1110     992.0       47    SwPowerCap   |==================              |
    3475.977     1110     991.9       47    SwPowerCap   |==================              |
    3526.746     1110     991.9       47    SwPowerCap   |==================              |
    3577.715     1125     991.8       47    SwPowerCap   |==================              |
    3628.608     1125     991.8       47    SwPowerCap   |==================              |
    3679.560     1110     992.2       47    SwPowerCap   |==================              |
    3730.447     1110     992.2       47    SwPowerCap   |==================              |
    3781.304     1110     991.9       47    SwPowerCap   |==================              |
    3832.248     1110     991.9       47    SwPowerCap   |==================              |
    3883.121     1110     991.5       47    SwPowerCap   |==================              |
    3934.056     1110     991.5       47    SwPowerCap   |==================              |
    3984.887     1110     991.5       47    SwPowerCap   |==================              |
    4035.817     1110     991.5       47    SwPowerCap   |==================              |
Average Runtime: 13663.4 us
Average Throughput: 5150.15 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
cuBLASLt M 32768 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3867.510 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3769 J (avg 974.7 W over window)
SM Clock: avg 1269.2 MHz sd 123.6 MHz min 1132 MHz max 1965 MHz
Power: avg 886.0 W min 255.336 W max 1009.33 W
Temp: avg 47.4 C min 34 C max 49 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.166     1965     255.3       34          none   |================================|
      51.900     1965     255.3       34          none   |================================|
     102.980     1492     309.7       36          none   |========================        |
     153.747     1492     309.7       36          none   |========================        |
     204.840     1290     388.6       43    SwPowerCap   |=====================           |
     255.564     1290     388.6       43    SwPowerCap   |=====================           |
     306.414     1290     466.9       45    SwPowerCap   |=====================           |
     357.197     1290     466.9       45    SwPowerCap   |=====================           |
     408.080     1297     545.6       46    SwPowerCap   |=====================           |
     458.828     1297     545.6       46    SwPowerCap   |=====================           |
     509.791     1297     608.4       47    SwPowerCap   |=====================           |
     560.570     1132     608.4       47    SwPowerCap   |==================              |
     611.621     1132     692.9       47    SwPowerCap   |==================              |
     662.395     1237     754.3       46    SwPowerCap   |====================            |
     713.488     1237     754.3       46    SwPowerCap   |====================            |
     764.231     1237     838.9       47    SwPowerCap   |====================            |
     815.292     1237     838.9       47    SwPowerCap   |====================            |
     866.073     1237     913.1       47    SwPowerCap   |====================            |
     917.146     1237     913.1       47    SwPowerCap   |====================            |
     967.886     1252     986.0       48    SwPowerCap   |====================            |
    1018.977     1252     986.0       48    SwPowerCap   |====================            |
    1069.765     1237    1009.3       48    SwPowerCap   |====================            |
    1120.832     1237    1009.3       48    SwPowerCap   |====================            |
    1171.786     1237    1000.2       48    SwPowerCap   |====================            |
    1222.832     1237    1000.2       48    SwPowerCap   |====================            |
    1273.579     1237     995.7       48    SwPowerCap   |====================            |
    1324.479     1237     995.7       48    SwPowerCap   |====================            |
    1375.272     1237     990.2       48    SwPowerCap   |====================            |
    1426.104     1237     990.2       48    SwPowerCap   |====================            |
    1476.870     1267     986.0       48    SwPowerCap   |=====================           |
    1527.834     1267     986.0       48    SwPowerCap   |=====================           |
    1578.620     1237     989.0       48    SwPowerCap   |====================            |
    1629.707     1237     989.0       48    SwPowerCap   |====================            |
    1680.463     1237     991.2       48    SwPowerCap   |====================            |
    1731.508     1237     991.2       48    SwPowerCap   |====================            |
    1782.289     1252     991.4       48    SwPowerCap   |====================            |
    1833.337     1252     991.4       48    SwPowerCap   |====================            |
    1884.072     1237     990.4       48    SwPowerCap   |====================            |
    1934.100     1237     990.4       48    SwPowerCap   |====================            |
    1984.874     1252     988.7       49    SwPowerCap   |====================            |
    2035.901     1252     988.7       49    SwPowerCap   |====================            |
    2086.694     1252     990.1       48    SwPowerCap   |====================            |
    2137.766     1252     990.1       48    SwPowerCap   |====================            |
    2188.726     1237     990.5       49    SwPowerCap   |====================            |
    2239.689     1237     990.5       49    SwPowerCap   |====================            |
    2290.455     1237     990.8       49    SwPowerCap   |====================            |
    2341.286     1237     990.8       49    SwPowerCap   |====================            |
    2392.093     1237     990.8       49    SwPowerCap   |====================            |
    2442.939     1237     990.8       49    SwPowerCap   |====================            |
    2493.687     1237     989.4       49    SwPowerCap   |====================            |
    2544.698     1237     989.4       49    SwPowerCap   |====================            |
    2595.466     1252     989.8       49    SwPowerCap   |====================            |
    2646.484     1252     989.8       49    SwPowerCap   |====================            |
    2697.256     1252     990.1       49    SwPowerCap   |====================            |
    2748.232     1252     990.1       49    SwPowerCap   |====================            |
    2799.021     1252     990.3       49    SwPowerCap   |====================            |
    2849.948     1252     990.3       49    SwPowerCap   |====================            |
    2900.773     1237     990.2       49    SwPowerCap   |====================            |
    2951.709     1237     990.2       49    SwPowerCap   |====================            |
    3002.618     1237     989.7       49    SwPowerCap   |====================            |
    3053.524     1237     989.7       49    SwPowerCap   |====================            |
    3104.404     1237     988.6       49    SwPowerCap   |====================            |
    3155.318     1237     988.6       49    SwPowerCap   |====================            |
    3206.162     1237     989.5       49    SwPowerCap   |====================            |
    3257.070     1237     989.5       49    SwPowerCap   |====================            |
    3307.825     1237     989.3       49    SwPowerCap   |====================            |
    3358.695     1237     989.3       49    SwPowerCap   |====================            |
    3409.569     1252     989.7       49    SwPowerCap   |====================            |
    3460.374     1252     989.7       49    SwPowerCap   |====================            |
    3511.292     1237     989.5       49    SwPowerCap   |====================            |
    3562.145     1237     989.5       49    SwPowerCap   |====================            |
    3613.056     1237     990.6       49    SwPowerCap   |====================            |
    3663.961     1237     989.7       49    SwPowerCap   |====================            |
    3714.826     1237     989.7       49    SwPowerCap   |====================            |
    3765.723     1237     990.6       49    SwPowerCap   |====================            |
    3816.627     1237     990.6       49    SwPowerCap   |====================            |
Average Runtime: 12937.4 us
Average Throughput: 5439.18 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
cuBLASLt M 32768 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4095.054 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4024 J (avg 982.9 W over window)
SM Clock: avg 1133.3 MHz sd 134.8 MHz min 1057 MHz max 1965 MHz
Power: avg 895.0 W min 249.786 W max 1010.91 W
Temp: avg 45.2 C min 32 C max 47 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.097     1965     249.8       32          none   |================================|
      51.812     1965     255.8       32          none   |================================|
     102.740     1117     255.8       32          none   |==================              |
     153.586     1117     328.5       40          none   |==================              |
     204.459     1095     404.9       41    SwPowerCap   |==================              |
     271.455     1095     404.9       41    SwPowerCap   |==================              |
     322.267     1132     484.3       43    SwPowerCap   |==================              |
     373.150     1132     484.3       43    SwPowerCap   |==================              |
     423.995     1177     563.4       44    SwPowerCap   |===================             |
     474.815     1177     563.4       44    SwPowerCap   |===================             |
     525.661     1177     645.8       44    SwPowerCap   |===================             |
     576.386     1177     645.8       44    SwPowerCap   |===================             |
     627.171     1057     732.6       45    SwPowerCap   |=================               |
     678.881     1057     732.6       45    SwPowerCap   |=================               |
     729.547     1072     790.4       44    SwPowerCap   |=================               |
     780.281     1072     790.4       44    SwPowerCap   |=================               |
     831.016     1072     863.8       45    SwPowerCap   |=================               |
     881.829     1072     863.8       45    SwPowerCap   |=================               |
     932.575     1102     937.9       45    SwPowerCap   |==================              |
     983.455     1102     937.9       45    SwPowerCap   |==================              |
    1034.275     1125    1010.9       45    SwPowerCap   |==================              |
    1085.076     1125    1010.9       45    SwPowerCap   |==================              |
    1135.841     1110    1010.3       45    SwPowerCap   |==================              |
    1186.537     1110    1010.3       45    SwPowerCap   |==================              |
    1238.323     1110    1008.5       46    SwPowerCap   |==================              |
    1289.147     1110    1008.5       46    SwPowerCap   |==================              |
    1339.977     1110    1002.6       46    SwPowerCap   |==================              |
    1390.749     1110    1002.6       46    SwPowerCap   |==================              |
    1441.469     1110     997.3       46    SwPowerCap   |==================              |
    1492.189     1110     997.3       46    SwPowerCap   |==================              |
    1542.890     1110     992.4       46    SwPowerCap   |==================              |
    1593.528     1110     992.4       46    SwPowerCap   |==================              |
    1644.236     1110     990.1       46    SwPowerCap   |==================              |
    1694.964     1110     990.1       46    SwPowerCap   |==================              |
    1745.605     1110     991.7       46    SwPowerCap   |==================              |
    1796.450     1110     991.7       46    SwPowerCap   |==================              |
    1847.126     1110     992.4       46    SwPowerCap   |==================              |
    1898.038     1110     992.4       46    SwPowerCap   |==================              |
    1949.693     1110     992.2       46    SwPowerCap   |==================              |
    2005.831     1110     991.4       46    SwPowerCap   |==================              |
    2056.724     1110     991.4       46    SwPowerCap   |==================              |
    2107.586     1110     991.3       46    SwPowerCap   |==================              |
    2158.361     1110     991.3       46    SwPowerCap   |==================              |
    2209.179     1125     991.9       46    SwPowerCap   |==================              |
    2260.070     1125     991.9       46    SwPowerCap   |==================              |
    2310.901     1110     991.6       46    SwPowerCap   |==================              |
    2361.705     1110     991.6       46    SwPowerCap   |==================              |
    2412.538     1110     991.5       46    SwPowerCap   |==================              |
    2463.390     1110     991.5       46    SwPowerCap   |==================              |
    2514.312     1087     991.3       46    SwPowerCap   |==================              |
    2565.067     1087     991.3       46    SwPowerCap   |==================              |
    2615.840     1110     991.7       46    SwPowerCap   |==================              |
    2667.600     1110     991.7       46    SwPowerCap   |==================              |
    2718.356     1125     991.4       46    SwPowerCap   |==================              |
    2769.280     1125     991.4       46    SwPowerCap   |==================              |
    2820.070     1110     992.6       47    SwPowerCap   |==================              |
    2870.899     1110     992.6       47    SwPowerCap   |==================              |
    2921.768     1125     992.5       47    SwPowerCap   |==================              |
    2972.607     1125     992.5       47    SwPowerCap   |==================              |
    3023.552     1110     992.8       47    SwPowerCap   |==================              |
    3074.381     1110     992.8       47    SwPowerCap   |==================              |
    3125.236     1125     992.9       47    SwPowerCap   |==================              |
    3176.071     1125     992.9       47    SwPowerCap   |==================              |
    3226.881     1110     993.4       47    SwPowerCap   |==================              |
    3277.665     1110     993.4       47    SwPowerCap   |==================              |
    3328.522     1110     992.7       47    SwPowerCap   |==================              |
    3379.455     1110     992.7       47    SwPowerCap   |==================              |
    3430.282     1125     992.9       47    SwPowerCap   |==================              |
    3481.066     1125     992.9       47    SwPowerCap   |==================              |
    3531.924     1110     993.0       47    SwPowerCap   |==================              |
    3582.728     1110     993.0       47    SwPowerCap   |==================              |
    3633.484     1110     992.8       47    SwPowerCap   |==================              |
    3684.338     1110     992.8       47    SwPowerCap   |==================              |
    3735.147     1110     992.9       47    SwPowerCap   |==================              |
    3785.987     1110     992.9       47    SwPowerCap   |==================              |
    3836.723     1110     991.4       47    SwPowerCap   |==================              |
    3887.542     1110     991.4       47    SwPowerCap   |==================              |
    3938.381     1110     991.1       47    SwPowerCap   |==================              |
    3993.369     1110     991.1       47    SwPowerCap   |==================              |
    4044.183     1110     991.3       47    SwPowerCap   |==================              |
Average Runtime: 13661 us
Average Throughput: 5151.08 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
cuBLASLt M 32768 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4123.280 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4147 J (avg 1006.0 W over window)
SM Clock: avg 1110.3 MHz sd 170.6 MHz min 982 MHz max 1965 MHz
Power: avg 894.7 W min 257.071 W max 1016 W
Temp: avg 45.8 C min 33 C max 47 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.149     1965     279.9       33          none   |================================|
      51.977     1965     257.1       37          none   |================================|
     102.848     1965     257.1       37          none   |================================|
     153.651     1170     346.7       37          none   |===================             |
     204.467     1170     346.7       37          none   |===================             |
     255.276     1132     421.8       44    SwPowerCap   |==================              |
     306.056     1132     421.8       44    SwPowerCap   |==================              |
     356.903     1170     498.8       45    SwPowerCap   |===================             |
     407.766     1170     498.8       45    SwPowerCap   |===================             |
     458.618     1170     576.1       45    SwPowerCap   |===================             |
     509.640     1170     576.1       45    SwPowerCap   |===================             |
     560.403      982     652.3       45    SwPowerCap   |================                |
     611.444      982     652.3       45    SwPowerCap   |================                |
     662.218     1057     738.0       45    SwPowerCap   |=================               |
     713.281     1057     738.0       45    SwPowerCap   |=================               |
     764.006     1057     811.8       46    SwPowerCap   |=================               |
     815.019     1072     811.8       46    SwPowerCap   |=================               |
     865.771     1072     871.0       46    SwPowerCap   |=================               |
     915.969     1080     871.0       46    SwPowerCap   |==================              |
     966.710     1080     931.9       46    SwPowerCap   |==================              |
    1017.701     1080    1016.0       46    SwPowerCap   |==================              |
    1068.459     1080    1016.0       46    SwPowerCap   |==================              |
    1119.352     1065    1004.2       46    SwPowerCap   |=================               |
    1170.143     1065    1004.2       46    SwPowerCap   |=================               |
    1221.161     1065    1003.8       46    SwPowerCap   |=================               |
    1271.956     1065    1003.8       46    SwPowerCap   |=================               |
    1322.914     1080    1000.3       46    SwPowerCap   |==================              |
    1373.670     1080    1000.3       46    SwPowerCap   |==================              |
    1424.699     1065     996.7       46    SwPowerCap   |=================               |
    1475.548     1065     996.7       46    SwPowerCap   |=================               |
    1526.624     1072     994.9       46    SwPowerCap   |=================               |
    1577.406     1072     994.9       46    SwPowerCap   |=================               |
    1628.472     1065     997.5       46    SwPowerCap   |=================               |
    1679.210     1065     997.5       46    SwPowerCap   |=================               |
    1730.299     1057     997.9       46    SwPowerCap   |=================               |
    1781.096     1057     997.9       46    SwPowerCap   |=================               |
    1832.165     1072     998.0       47    SwPowerCap   |=================               |
    1882.884     1072     998.0       47    SwPowerCap   |=================               |
    1932.986     1065     997.6       47    SwPowerCap   |=================               |
    1983.770     1065     997.6       47    SwPowerCap   |=================               |
    2034.757     1065     997.5       47    SwPowerCap   |=================               |
    2085.524     1065     997.5       47    SwPowerCap   |=================               |
    2136.455     1080     997.4       47    SwPowerCap   |==================              |
    2187.206     1080     997.4       47    SwPowerCap   |==================              |
    2238.153     1057     997.4       47    SwPowerCap   |=================               |
    2288.921     1057     997.4       47    SwPowerCap   |=================               |
    2339.838     1072     997.5       47    SwPowerCap   |=================               |
    2390.586     1072     997.5       47    SwPowerCap   |=================               |
    2441.623     1072     997.4       47    SwPowerCap   |=================               |
    2492.414     1072     997.4       47    SwPowerCap   |=================               |
    2543.502     1080     996.9       47    SwPowerCap   |==================              |
    2594.282     1080     996.9       47    SwPowerCap   |==================              |
    2645.384     1065     997.0       47    SwPowerCap   |=================               |
    2696.155     1065     997.0       47    SwPowerCap   |=================               |
    2747.226     1072     997.1       47    SwPowerCap   |=================               |
    2798.017     1072     997.1       47    SwPowerCap   |=================               |
    2849.121     1087     997.3       47    SwPowerCap   |==================              |
    2899.881     1087     997.3       47    SwPowerCap   |==================              |
    2950.965     1072     997.5       47    SwPowerCap   |=================               |
    3001.701     1072     997.5       47    SwPowerCap   |=================               |
    3052.698     1072     997.7       47    SwPowerCap   |=================               |
    3103.465     1072     997.7       47    SwPowerCap   |=================               |
    3154.387     1080     997.6       47    SwPowerCap   |==================              |
    3205.137     1080     997.6       47    SwPowerCap   |==================              |
    3256.125     1080     997.8       47    SwPowerCap   |==================              |
    3306.893     1080     997.8       47    SwPowerCap   |==================              |
    3357.795     1065     997.7       47    SwPowerCap   |=================               |
    3408.584     1065     997.7       47    SwPowerCap   |=================               |
    3459.573     1072     997.6       47    SwPowerCap   |=================               |
    3510.379     1072     997.6       47    SwPowerCap   |=================               |
    3561.447     1065     998.3       47    SwPowerCap   |=================               |
    3612.208     1065     998.3       47    SwPowerCap   |=================               |
    3663.239     1072     997.8       47    SwPowerCap   |=================               |
    3713.964     1072     997.8       47    SwPowerCap   |=================               |
    3765.042     1072     997.9       47    SwPowerCap   |=================               |
    3815.814     1072     997.9       47    SwPowerCap   |=================               |
    3866.832     1087     997.5       47    SwPowerCap   |==================              |
    3917.706     1065     997.5       47    SwPowerCap   |=================               |
    3970.705     1065     997.4       47    SwPowerCap   |=================               |
    4021.478     1065     997.7       47    SwPowerCap   |=================               |
    4072.502     1065     997.7       47    SwPowerCap   |=================               |
Average Runtime: 13808.2 us
Average Throughput: 5096.17 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
cuBLASLt M 32768 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4276.898 ms (84 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4211 J (avg 984.8 W over window)
SM Clock: avg 1076.4 MHz sd 142.2 MHz min 990 MHz max 1965 MHz
Power: avg 896.4 W min 257.268 W max 1007.6 W
Temp: avg 48.7 C min 35 C max 50 C
Throttle: SwPowerCap

Trace (84 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.132     1965     257.3       35          none   |================================|
      54.091     1965     257.3       35          none   |================================|
     105.012     1237     315.0       43          none   |====================            |
     155.983     1237     315.0       43          none   |====================            |
     206.965     1087     378.6       44    SwPowerCap   |==================              |
     257.917     1087     378.6       44    SwPowerCap   |==================              |
     308.870     1065     457.3       46    SwPowerCap   |=================               |
     359.798     1065     457.3       46    SwPowerCap   |=================               |
     411.723     1072     528.8       47    SwPowerCap   |=================               |
     462.706     1080     528.8       47    SwPowerCap   |==================              |
     513.576     1080     620.6       48    SwPowerCap   |==================              |
     564.500      990     620.6       48    SwPowerCap   |================                |
     615.446      990     700.6       47    SwPowerCap   |================                |
     666.409     1035     762.3       48    SwPowerCap   |=================               |
     717.230     1035     762.3       48    SwPowerCap   |=================               |
     768.125     1042     845.6       48    SwPowerCap   |=================               |
     819.119     1042     845.6       48    SwPowerCap   |=================               |
     869.970     1050     919.4       48    SwPowerCap   |=================               |
     920.851     1050     919.4       48    SwPowerCap   |=================               |
     971.733     1050     992.9       48    SwPowerCap   |=================               |
    1022.683     1050     992.9       48    SwPowerCap   |=================               |
    1073.657     1050    1007.6       49    SwPowerCap   |=================               |
    1124.578     1050    1007.6       49    SwPowerCap   |=================               |
    1175.538     1050    1000.2       49    SwPowerCap   |=================               |
    1226.448     1050    1000.2       49    SwPowerCap   |=================               |
    1277.432     1050     996.6       49    SwPowerCap   |=================               |
    1328.349     1050     996.6       49    SwPowerCap   |=================               |
    1379.283     1050     991.6       49    SwPowerCap   |=================               |
    1430.186     1050     991.6       49    SwPowerCap   |=================               |
    1481.137     1050     985.6       49    SwPowerCap   |=================               |
    1532.066     1050     985.6       49    SwPowerCap   |=================               |
    1583.041     1050     987.7       49    SwPowerCap   |=================               |
    1633.898     1050     987.7       49    SwPowerCap   |=================               |
    1684.861     1050     988.4       49    SwPowerCap   |=================               |
    1735.708     1050     988.4       49    SwPowerCap   |=================               |
    1786.575     1050     989.4       49    SwPowerCap   |=================               |
    1837.507     1050     989.4       49    SwPowerCap   |=================               |
    1888.283     1057     989.6       50    SwPowerCap   |=================               |
    1939.179     1057     989.6       50    SwPowerCap   |=================               |
    1989.994     1057     989.9       50    SwPowerCap   |=================               |
    2040.974     1057     989.9       50    SwPowerCap   |=================               |
    2091.707     1050     990.0       50    SwPowerCap   |=================               |
    2142.686     1050     990.0       50    SwPowerCap   |=================               |
    2193.455     1050     990.0       50    SwPowerCap   |=================               |
    2244.507     1050     990.0       50    SwPowerCap   |=================               |
    2295.308     1050     990.0       50    SwPowerCap   |=================               |
    2345.381     1050     990.0       50    SwPowerCap   |=================               |
    2397.159     1050     990.2       50    SwPowerCap   |=================               |
    2448.223     1050     990.2       50    SwPowerCap   |=================               |
    2498.911     1050     990.5       50    SwPowerCap   |=================               |
    2549.869     1050     990.5       50    SwPowerCap   |=================               |
    2600.557     1050     990.6       50    SwPowerCap   |=================               |
    2650.588     1050     990.6       50    SwPowerCap   |=================               |
    2701.380     1050     991.2       50    SwPowerCap   |=================               |
    2752.305     1050     991.2       50    SwPowerCap   |=================               |
    2803.113     1050     991.0       50    SwPowerCap   |=================               |
    2854.038     1050     991.0       50    SwPowerCap   |=================               |
    2904.826     1050     991.0       50    SwPowerCap   |=================               |
    2955.737     1050     991.0       50    SwPowerCap   |=================               |
    3006.523     1050     990.8       50    SwPowerCap   |=================               |
    3057.573     1050     990.8       50    SwPowerCap   |=================               |
    3108.369     1050     990.6       50    SwPowerCap   |=================               |
    3159.422     1050     990.6       50    SwPowerCap   |=================               |
    3210.192     1050     990.3       50    SwPowerCap   |=================               |
    3261.242     1050     990.3       50    SwPowerCap   |=================               |
    3312.017     1050     990.3       50    SwPowerCap   |=================               |
    3363.077     1050     990.3       50    SwPowerCap   |=================               |
    3413.819     1050     990.0       50    SwPowerCap   |=================               |
    3464.858     1050     990.0       50    SwPowerCap   |=================               |
    3515.622     1050     990.0       50    SwPowerCap   |=================               |
    3565.648     1042     990.0       50    SwPowerCap   |=================               |
    3616.417     1042     990.1       50    SwPowerCap   |=================               |
    3667.446     1042     990.2       50    SwPowerCap   |=================               |
    3718.208     1042     990.2       50    SwPowerCap   |=================               |
    3769.186     1050     990.4       50    SwPowerCap   |=================               |
    3820.073     1050     990.4       50    SwPowerCap   |=================               |
    3870.859     1050     990.1       50    SwPowerCap   |=================               |
    3921.676     1050     990.1       50    SwPowerCap   |=================               |
    3972.569     1050     990.2       50    SwPowerCap   |=================               |
    4023.383     1050     990.2       50    SwPowerCap   |=================               |
    4073.423     1050     990.5       50    SwPowerCap   |=================               |
    4124.207     1050     990.5       50    SwPowerCap   |=================               |
    4175.237     1050     990.9       50    SwPowerCap   |=================               |
    4226.026     1050     990.9       50    SwPowerCap   |=================               |
Average Runtime: 14248.6 us
Average Throughput: 4938.65 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
cuBLASLt M 32768 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4119.270 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4056 J (avg 984.7 W over window)
SM Clock: avg 1121.5 MHz sd 142.3 MHz min 1057 MHz max 1965 MHz
Power: avg 899.5 W min 276.19 W max 1008.14 W
Temp: avg 60.0 C min 47 C max 62 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.109     1965     276.2       47          none   |================================|
      53.453     1965     276.2       47          none   |================================|
     104.146     1342     354.2       54    SwPowerCap   |======================          |
     155.032     1342     354.2       54    SwPowerCap   |======================          |
     205.738     1057     427.6       56    SwPowerCap   |=================               |
     256.753     1057     427.6       56    SwPowerCap   |=================               |
     307.427     1177     492.2       57    SwPowerCap   |===================             |
     358.370     1177     492.2       57    SwPowerCap   |===================             |
     409.087     1185     578.4       59    SwPowerCap   |===================             |
     459.991     1185     578.4       59    SwPowerCap   |===================             |
     510.668     1185     657.2       59    SwPowerCap   |===================             |
     561.606     1185     657.2       59    SwPowerCap   |===================             |
     612.297     1080     714.1       59    SwPowerCap   |==================              |
     663.261     1080     714.1       59    SwPowerCap   |==================              |
     713.933     1080     795.2       59    SwPowerCap   |==================              |
     764.957     1080     795.2       59    SwPowerCap   |==================              |
     815.677     1095     853.4       60    SwPowerCap   |==================              |
     866.670     1095     853.4       60    SwPowerCap   |==================              |
     917.371     1080     936.8       60    SwPowerCap   |==================              |
     968.368     1080     936.8       60    SwPowerCap   |==================              |
    1019.078     1117    1008.1       60    SwPowerCap   |==================              |
    1070.040     1117    1008.1       60    SwPowerCap   |==================              |
    1120.761     1080    1004.5       60    SwPowerCap   |==================              |
    1171.613     1080    1004.5       60    SwPowerCap   |==================              |
    1222.440     1102    1002.6       60    SwPowerCap   |==================              |
    1273.348     1102    1002.6       60    SwPowerCap   |==================              |
    1324.039     1080     999.9       61    SwPowerCap   |==================              |
    1374.925     1080     999.9       61    SwPowerCap   |==================              |
    1425.627     1080     994.5       61    SwPowerCap   |==================              |
    1476.497     1080     994.5       61    SwPowerCap   |==================              |
    1527.201     1080     991.6       61    SwPowerCap   |==================              |
    1578.061     1080     991.6       61    SwPowerCap   |==================              |
    1628.860     1080     993.1       61    SwPowerCap   |==================              |
    1679.668     1080     993.1       61    SwPowerCap   |==================              |
    1730.499     1087     994.0       61    SwPowerCap   |==================              |
    1781.373     1087     994.0       61    SwPowerCap   |==================              |
    1832.231     1102     995.1       61    SwPowerCap   |==================              |
    1883.053     1102     995.1       61    SwPowerCap   |==================              |
    1933.910     1080     995.3       61    SwPowerCap   |==================              |
    1984.788     1080     995.3       61    SwPowerCap   |==================              |
    2035.651     1080     994.6       61    SwPowerCap   |==================              |
    2086.512     1080     994.6       61    SwPowerCap   |==================              |
    2137.370     1080     993.9       61    SwPowerCap   |==================              |
    2188.105     1080     993.9       61    SwPowerCap   |==================              |
    2239.136     1080     993.7       61    SwPowerCap   |==================              |
    2289.807     1080     993.7       61    SwPowerCap   |==================              |
    2340.668     1080     993.3       61    SwPowerCap   |==================              |
    2391.365     1080     993.3       61    SwPowerCap   |==================              |
    2442.201     1080     993.8       61    SwPowerCap   |==================              |
    2492.913     1095     993.8       61    SwPowerCap   |==================              |
    2543.835     1095     993.9       61    SwPowerCap   |==================              |
    2594.568     1102     993.7       61    SwPowerCap   |==================              |
    2645.581     1102     993.7       61    SwPowerCap   |==================              |
    2696.304     1080     993.1       61    SwPowerCap   |==================              |
    2747.297     1080     993.1       61    SwPowerCap   |==================              |
    2798.009     1102     993.1       61    SwPowerCap   |==================              |
    2848.969     1102     993.1       61    SwPowerCap   |==================              |
    2899.683     1087     993.3       61    SwPowerCap   |==================              |
    2950.691     1087     993.3       61    SwPowerCap   |==================              |
    3001.387     1102     993.6       61    SwPowerCap   |==================              |
    3052.300     1102     993.6       61    SwPowerCap   |==================              |
    3103.007     1080     993.4       61    SwPowerCap   |==================              |
    3153.857     1080     993.4       61    SwPowerCap   |==================              |
    3204.580     1080     993.2       61    SwPowerCap   |==================              |
    3255.563     1080     993.2       61    SwPowerCap   |==================              |
    3306.262     1080     993.2       61    SwPowerCap   |==================              |
    3357.120     1080     993.2       61    SwPowerCap   |==================              |
    3407.808     1087     992.9       61    SwPowerCap   |==================              |
    3458.651     1087     992.9       61    SwPowerCap   |==================              |
    3509.355     1080     993.0       61    SwPowerCap   |==================              |
    3560.295     1080     993.0       61    SwPowerCap   |==================              |
    3611.001     1102     993.0       61    SwPowerCap   |==================              |
    3661.963     1102     993.0       61    SwPowerCap   |==================              |
    3712.674     1080     993.3       61    SwPowerCap   |==================              |
    3763.700     1080     993.3       61    SwPowerCap   |==================              |
    3814.425     1087     993.3       61    SwPowerCap   |==================              |
    3865.424     1087     993.3       61    SwPowerCap   |==================              |
    3916.124     1080     993.5       62    SwPowerCap   |==================              |
    3967.136     1080     993.5       62    SwPowerCap   |==================              |
    4017.810     1102     993.6       62    SwPowerCap   |==================              |
    4068.740     1102     993.6       62    SwPowerCap   |==================              |
Average Runtime: 13704.2 us
Average Throughput: 5134.84 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
cuBLASLt M 32768 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 4024.502 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4033 J (avg 1002.2 W over window)
SM Clock: avg 1185.0 MHz sd 130.4 MHz min 1095 MHz max 1965 MHz
Power: avg 894.8 W min 257.888 W max 1007 W
Temp: avg 47.5 C min 34 C max 49 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.107     1965     257.9       34          none   |================================|
      51.859     1965     257.9       34          none   |================================|
     101.931     1275     330.0       42          none   |=====================           |
     152.648     1275     330.0       42          none   |=====================           |
     203.693     1200     406.6       43    SwPowerCap   |====================            |
     254.413     1200     406.6       43    SwPowerCap   |====================            |
     305.326     1245     484.6       45    SwPowerCap   |====================            |
     356.027     1245     484.6       45    SwPowerCap   |====================            |
     407.042     1237     563.4       46    SwPowerCap   |====================            |
     457.774     1237     563.4       46    SwPowerCap   |====================            |
     508.647     1237     641.8       47    SwPowerCap   |====================            |
     559.359     1237     641.8       47    SwPowerCap   |====================            |
     610.156     1095     710.1       46    SwPowerCap   |==================              |
     660.842     1095     710.1       46    SwPowerCap   |==================              |
     711.641     1110     784.3       47    SwPowerCap   |==================              |
     763.439     1110     784.3       47    SwPowerCap   |==================              |
     814.394     1140     855.8       47    SwPowerCap   |===================             |
     867.190     1140     855.8       47    SwPowerCap   |===================             |
     918.258     1132     929.6       47    SwPowerCap   |==================              |
     969.178     1132     929.6       47    SwPowerCap   |==================              |
    1019.978     1170    1002.2       48    SwPowerCap   |===================             |
    1070.874     1170    1002.2       48    SwPowerCap   |===================             |
    1121.743     1170    1007.0       48    SwPowerCap   |===================             |
    1172.630     1170    1007.0       48    SwPowerCap   |===================             |
    1223.492     1162    1004.3       48    SwPowerCap   |===================             |
    1274.352     1162    1004.3       48    SwPowerCap   |===================             |
    1325.312     1155     998.1       48    SwPowerCap   |===================             |
    1376.132     1155     998.1       48    SwPowerCap   |===================             |
    1426.975     1162     993.9       48    SwPowerCap   |===================             |
    1477.886     1162     993.9       48    SwPowerCap   |===================             |
    1528.684     1162     989.0       48    SwPowerCap   |===================             |
    1579.636     1162     989.0       48    SwPowerCap   |===================             |
    1630.429     1162     992.2       48    SwPowerCap   |===================             |
    1681.286     1162     992.2       48    SwPowerCap   |===================             |
    1732.132     1102     993.4       48    SwPowerCap   |==================              |
    1782.996     1102     993.4       48    SwPowerCap   |==================              |
    1833.899     1162     995.0       48    SwPowerCap   |===================             |
    1886.739     1162     994.7       48    SwPowerCap   |===================             |
    1940.735     1162     994.7       48    SwPowerCap   |===================             |
    1991.731     1162     994.8       48    SwPowerCap   |===================             |
    2042.470     1162     994.8       48    SwPowerCap   |===================             |
    2093.455     1162     994.1       48    SwPowerCap   |===================             |
    2144.151     1162     994.1       48    SwPowerCap   |===================             |
    2195.157     1162     994.2       49    SwPowerCap   |===================             |
    2245.851     1162     994.2       49    SwPowerCap   |===================             |
    2296.848     1155     994.6       49    SwPowerCap   |===================             |
    2347.565     1155     994.6       49    SwPowerCap   |===================             |
    2398.601     1110     995.3       49    SwPowerCap   |==================              |
    2449.280     1110     995.3       49    SwPowerCap   |==================              |
    2501.267     1170     994.7       49    SwPowerCap   |===================             |
    2551.916     1170     994.7       49    SwPowerCap   |===================             |
    2602.714     1170     995.2       49    SwPowerCap   |===================             |
    2653.354     1170     995.2       49    SwPowerCap   |===================             |
    2704.131     1162     995.3       49    SwPowerCap   |===================             |
    2754.785     1162     995.3       49    SwPowerCap   |===================             |
    2805.588     1162     995.6       49    SwPowerCap   |===================             |
    2856.240     1162     995.6       49    SwPowerCap   |===================             |
    2907.208     1162     995.9       49    SwPowerCap   |===================             |
    2957.875     1162     995.9       49    SwPowerCap   |===================             |
    3008.859     1162     995.6       49    SwPowerCap   |===================             |
    3059.509     1162     995.6       49    SwPowerCap   |===================             |
    3110.477     1162     995.8       49    SwPowerCap   |===================             |
    3161.089     1162     995.8       49    SwPowerCap   |===================             |
    3212.055     1162     995.7       49    SwPowerCap   |===================             |
    3262.727     1162     995.7       49    SwPowerCap   |===================             |
    3313.698     1170     996.0       49    SwPowerCap   |===================             |
    3364.381     1170     996.0       49    SwPowerCap   |===================             |
    3415.382     1155     995.8       49    SwPowerCap   |===================             |
    3466.040     1155     995.8       49    SwPowerCap   |===================             |
    3516.899     1170     995.7       49    SwPowerCap   |===================             |
    3567.577     1170     995.7       49    SwPowerCap   |===================             |
    3618.342     1162     995.0       49    SwPowerCap   |===================             |
    3669.005     1162     995.0       49    SwPowerCap   |===================             |
    3719.772     1162     995.9       49    SwPowerCap   |===================             |
    3770.435     1162     995.9       49    SwPowerCap   |===================             |
    3821.247     1140     996.1       49    SwPowerCap   |===================             |
    3871.924     1140     996.1       49    SwPowerCap   |===================             |
    3923.002     1162     995.9       49    SwPowerCap   |===================             |
    3973.643     1162     995.9       49    SwPowerCap   |===================             |
Average Runtime: 13371.8 us
Average Throughput: 5262.48 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
cuBLASLt M 32768 SMs 0: algo 66, tile 23, stages 37, cluster shape 10, split-k 1
Window: 3867.328 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3839 J (avg 992.7 W over window)
SM Clock: avg 1275.6 MHz sd 141.8 MHz min 1162 MHz max 1965 MHz
Power: avg 886.4 W min 255.587 W max 1004.75 W
Temp: avg 46.8 C min 33 C max 49 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.140     1965     255.6       33          none   |================================|
      54.854     1965     255.6       33          none   |================================|
     105.759     1762     327.4       41          none   |=============================   |
     156.769     1762     327.4       41          none   |=============================   |
     207.647     1260     405.1       43    SwPowerCap   |=====================           |
     258.553     1260     405.1       43    SwPowerCap   |=====================           |
     309.412     1290     484.1       44    SwPowerCap   |=====================           |
     360.283     1290     484.1       44    SwPowerCap   |=====================           |
     411.205     1290     549.3       45    SwPowerCap   |=====================           |
     461.966     1290     549.3       45    SwPowerCap   |=====================           |
     512.896     1162     628.6       46    SwPowerCap   |===================             |
     563.727     1162     628.6       46    SwPowerCap   |===================             |
     614.603     1222     707.6       46    SwPowerCap   |====================            |
     665.534     1222     707.6       46    SwPowerCap   |====================            |
     716.407     1237     771.2       46    SwPowerCap   |====================            |
     767.354     1237     771.2       46    SwPowerCap   |====================            |
     818.251     1237     854.7       46    SwPowerCap   |====================            |
     869.110     1237     854.7       46    SwPowerCap   |====================            |
     919.993     1252     928.6       47    SwPowerCap   |====================            |
     970.930     1252     928.6       47    SwPowerCap   |====================            |
    1021.791     1252    1001.4       47    SwPowerCap   |====================            |
    1071.827     1252    1001.4       47    SwPowerCap   |====================            |
    1122.559     1252    1004.8       47    SwPowerCap   |====================            |
    1173.443     1252    1004.8       47    SwPowerCap   |====================            |
    1224.237     1237    1001.5       47    SwPowerCap   |====================            |
    1275.088     1237    1001.5       47    SwPowerCap   |====================            |
    1325.916     1237     995.5       47    SwPowerCap   |====================            |
    1376.662     1237     995.5       47    SwPowerCap   |====================            |
    1427.576     1237     989.0       47    SwPowerCap   |====================            |
    1478.316     1237     989.0       47    SwPowerCap   |====================            |
    1529.129     1237     988.4       47    SwPowerCap   |====================            |
    1579.939     1252     990.6       47    SwPowerCap   |====================            |
    1630.796     1252     990.6       48    SwPowerCap   |====================            |
    1681.625     1237     991.3       47    SwPowerCap   |====================            |
    1732.422     1237     991.3       47    SwPowerCap   |====================            |
    1783.256     1252     991.9       48    SwPowerCap   |====================            |
    1834.063     1252     991.9       48    SwPowerCap   |====================            |
    1884.969     1237     991.8       48    SwPowerCap   |====================            |
    1935.813     1237     991.8       48    SwPowerCap   |====================            |
    1986.670     1237     989.5       48    SwPowerCap   |====================            |
    2037.482     1237     989.5       48    SwPowerCap   |====================            |
    2088.439     1237     990.6       48    SwPowerCap   |====================            |
    2139.171     1237     990.6       48    SwPowerCap   |====================            |
    2190.002     1237     989.0       48    SwPowerCap   |====================            |
    2240.793     1237     989.0       48    SwPowerCap   |====================            |
    2291.543     1237     989.6       48    SwPowerCap   |====================            |
    2342.374     1237     989.6       48    SwPowerCap   |====================            |
    2393.060     1237     989.6       48    SwPowerCap   |====================            |
    2443.921     1237     989.6       48    SwPowerCap   |====================            |
    2494.635     1237     990.0       48    SwPowerCap   |====================            |
    2545.590     1237     990.0       48    SwPowerCap   |====================            |
    2596.285     1252     990.1       48    SwPowerCap   |====================            |
    2647.256     1252     990.1       48    SwPowerCap   |====================            |
    2697.917     1267     991.7       48    SwPowerCap   |=====================           |
    2748.934     1267     991.7       48    SwPowerCap   |=====================           |
    2799.778     1237     991.7       48    SwPowerCap   |====================            |
    2850.612     1237     991.7       48    SwPowerCap   |====================            |
    2901.297     1237     991.4       48    SwPowerCap   |====================            |
    2952.175     1237     991.4       48    SwPowerCap   |====================            |
    3002.859     1237     991.3       48    SwPowerCap   |====================            |
    3053.735     1237     991.3       48    SwPowerCap   |====================            |
    3104.643     1237     989.5       48    SwPowerCap   |====================            |
    3155.497     1237     989.5       48    SwPowerCap   |====================            |
    3206.262     1252     990.3       48    SwPowerCap   |====================            |
    3257.087     1252     990.3       48    SwPowerCap   |====================            |
    3307.943     1252     990.3       49    SwPowerCap   |====================            |
    3358.754     1252     990.3       49    SwPowerCap   |====================            |
    3409.612     1237     990.6       49    SwPowerCap   |====================            |
    3460.318     1237     990.6       49    SwPowerCap   |====================            |
    3511.227     1237     990.6       48    SwPowerCap   |====================            |
    3562.017     1237     990.6       48    SwPowerCap   |====================            |
    3612.823     1252     990.3       49    SwPowerCap   |====================            |
    3663.674     1252     990.3       49    SwPowerCap   |====================            |
    3714.563     1237     989.5       49    SwPowerCap   |====================            |
    3765.415     1237     989.5       49    SwPowerCap   |====================            |
    3816.271     1260     988.7       49    SwPowerCap   |=====================           |
Average Runtime: 12914.1 us
Average Throughput: 5448.99 TFLOP/s
```

</details>
