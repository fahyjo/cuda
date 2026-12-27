# bf16 GEMM Sample (Single)

## Square Shapes

### 2048x2048x2048

<details>
<summary>10 runs</summary>

```
Shape: 2048 * 2048 * 2048
Die SMs: 70 / 78, task rows: 4 / 4
Allocated device memory
Initialized device memory
Window: 356.834 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 345 J (avg 968.9 W over window)
SM Clock: avg 1815.7 MHz sd 94.6 MHz min 1747 MHz max 1965 MHz
Power: avg 326.7 W min 225.061 W max 466.084 W
Temp: avg 34.9 C min 28 C max 40 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.116     1965     225.1       28          none   |================================|
      52.334     1965     225.1       28          none   |================================|
     103.158     1747     302.1       36          none   |============================    |
     153.906     1747     302.1       36          none   |============================    |
     204.623     1762     383.4       38    SwPowerCap   |=============================   |
     255.447     1762     383.4       38    SwPowerCap   |=============================   |
     306.143     1762     466.1       40    SwPowerCap   |=============================   |
Average Runtime: 15.829 us
Average Throughput: 1085.34 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Die SMs: 76 / 72, task rows: 4 / 4
Allocated device memory
Initialized device memory
Window: 357.018 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 349 J (avg 977.9 W over window)
SM Clock: avg 1840.7 MHz sd 107.8 MHz min 1740 MHz max 1965 MHz
Power: avg 305.6 W min 224.124 W max 404.518 W
Temp: avg 34.9 C min 30 C max 39 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.167     1965     224.1       30          none   |================================|
      52.075     1965     231.0       30          none   |================================|
     102.844     1965     231.0       30          none   |================================|
     153.758     1740     322.0       38          none   |============================    |
     204.587     1740     322.0       38          none   |============================    |
     255.527     1755     404.5       39    SwPowerCap   |=============================   |
     306.310     1755     404.5       39    SwPowerCap   |=============================   |
Average Runtime: 15.9878 us
Average Throughput: 1074.56 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Die SMs: 74 / 74, task rows: 4 / 4
Allocated device memory
Initialized device memory
Window: 356.372 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 335 J (avg 941.3 W over window)
SM Clock: avg 1840.4 MHz sd 95.1 MHz min 1732 MHz max 1965 MHz
Power: avg 303.8 W min 213.889 W max 435.022 W
Temp: avg 34.1 C min 27 C max 39 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.184     1965     213.9       27          none   |================================|
      51.358     1965     213.9       27          none   |================================|
     102.254     1867     274.3       36          none   |==============================  |
     153.113     1867     274.3       36          none   |==============================  |
     203.925     1732     357.7       37    SwPowerCap   |============================    |
     254.752     1732     357.7       37    SwPowerCap   |============================    |
     305.575     1755     435.0       39    SwPowerCap   |=============================   |
Average Runtime: 15.9647 us
Average Throughput: 1076.12 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Die SMs: 76 / 72, task rows: 4 / 4
Allocated device memory
Initialized device memory
Window: 356.008 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 347 J (avg 977.1 W over window)
SM Clock: avg 1842.7 MHz sd 106.2 MHz min 1740 MHz max 1965 MHz
Power: avg 327.6 W min 223.218 W max 441.926 W
Temp: avg 41.4 C min 35 C max 46 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.270     1965     223.2       35          none   |================================|
      51.495     1965     223.2       35          none   |================================|
     102.444     1965     275.3       42          none   |================================|
     152.864     1740     343.8       42          none   |============================    |
     203.445     1740     343.8       44          none   |============================    |
     254.531     1762     441.9       46    SwPowerCap   |=============================   |
     305.188     1762     441.9       46    SwPowerCap   |=============================   |
Average Runtime: 15.922 us
Average Throughput: 1079 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Die SMs: 74 / 74, task rows: 4 / 4
Allocated device memory
Initialized device memory
Window: 357.156 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 335 J (avg 940.7 W over window)
SM Clock: avg 1804.3 MHz sd 102.3 MHz min 1725 MHz max 1965 MHz
Power: avg 328.5 W min 226.53 W max 466.989 W
Temp: avg 35.1 C min 28 C max 40 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.210     1965     226.5       28          none   |================================|
      51.526     1965     226.5       28          none   |================================|
     102.495     1755     304.8       37          none   |=============================   |
     153.395     1755     304.8       37          none   |=============================   |
     204.367     1725     385.1       38    SwPowerCap   |============================    |
     255.330     1725     385.1       38    SwPowerCap   |============================    |
     306.275     1740     467.0       40    SwPowerCap   |============================    |
Average Runtime: 16.2058 us
Average Throughput: 1060.1 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Die SMs: 74 / 74, task rows: 4 / 4
Allocated device memory
Initialized device memory
Window: 357.445 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 354 J (avg 992.0 W over window)
SM Clock: avg 1826.6 MHz sd 101.4 MHz min 1717 MHz max 1965 MHz
Power: avg 330.4 W min 244.119 W max 463.534 W
Temp: avg 47.0 C min 43 C max 53 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.124     1965     244.1       43          none   |================================|
      52.782     1965     244.1       43          none   |================================|
     103.453     1845     307.6       43          none   |==============================  |
     154.326     1845     307.6       43          none   |==============================  |
     204.966     1717     372.7       52    SwPowerCap   |============================    |
     255.895     1717     372.7       52    SwPowerCap   |============================    |
     306.571     1732     463.5       53    SwPowerCap   |============================    |
Average Runtime: 16.1549 us
Average Throughput: 1063.45 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Die SMs: 74 / 74, task rows: 4 / 4
Allocated device memory
Initialized device memory
Window: 361.901 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 286 J (avg 792.9 W over window)
SM Clock: avg 1827.9 MHz sd 66.8 MHz min 1770 MHz max 1965 MHz
Power: avg 315.7 W min 214.627 W max 416.283 W
Temp: avg 42.3 C min 34 C max 46 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.104     1965     214.6       34          none   |================================|
      51.618     1860     246.7       41          none   |==============================  |
     102.362     1860     246.7       41          none   |==============================  |
     153.289     1770     334.5       44    SwPowerCap   |=============================   |
     204.053     1770     334.5       44    SwPowerCap   |=============================   |
     254.995     1785     416.3       46    SwPowerCap   |=============================   |
     305.815     1785     416.3       46    SwPowerCap   |=============================   |
Average Runtime: 15.7573 us
Average Throughput: 1090.28 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Die SMs: 70 / 78, task rows: 4 / 4
Allocated device memory
Initialized device memory
Window: 355.463 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 346 J (avg 974.7 W over window)
SM Clock: avg 1857.7 MHz sd 93.2 MHz min 1770 MHz max 1965 MHz
Power: avg 305.3 W min 223.525 W max 404.768 W
Temp: avg 40.0 C min 34 C max 44 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.254     1965     223.5       34          none   |================================|
      51.891     1965     228.8       36          none   |================================|
     102.292     1965     228.8       36          none   |================================|
     153.283     1792     323.2       43          none   |=============================   |
     204.195     1770     323.2       43          none   |=============================   |
     254.290     1770     404.8       44    SwPowerCap   |=============================   |
     304.735     1777     404.8       44    SwPowerCap   |=============================   |
Average Runtime: 15.8116 us
Average Throughput: 1086.54 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Die SMs: 70 / 78, task rows: 4 / 4
Allocated device memory
Initialized device memory
Window: 357.167 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 306 J (avg 859.1 W over window)
SM Clock: avg 1834.1 MHz sd 113.6 MHz min 1725 MHz max 1965 MHz
Power: avg 326.3 W min 220.496 W max 427.209 W
Temp: avg 32.1 C min 27 C max 37 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.175     1965     220.5       27          none   |================================|
      51.944     1965     259.6       27          none   |================================|
     102.722     1965     259.6       27          none   |================================|
     153.643     1725     344.9       35    SwPowerCap   |============================    |
     204.442     1725     344.9       35    SwPowerCap   |============================    |
     255.378     1747     427.2       37    SwPowerCap   |============================    |
     306.256     1747     427.2       37    SwPowerCap   |============================    |
Average Runtime: 16.0112 us
Average Throughput: 1072.99 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Die SMs: 70 / 78, task rows: 4 / 4
Allocated device memory
Initialized device memory
Window: 358.581 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 343 J (avg 959.1 W over window)
SM Clock: avg 1829.9 MHz sd 117.4 MHz min 1717 MHz max 1965 MHz
Power: avg 324.8 W min 219.9 W max 427.941 W
Temp: avg 34.1 C min 29 C max 39 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.174     1965     219.9       29          none   |================================|
      51.956     1965     256.4       29          none   |================================|
     102.881     1965     256.4       29          none   |================================|
     153.635     1717     342.5       37    SwPowerCap   |============================    |
     204.431     1717     342.5       37    SwPowerCap   |============================    |
     255.145     1740     427.9       39    SwPowerCap   |============================    |
     308.032     1740     427.9       39    SwPowerCap   |============================    |
Average Runtime: 16.0952 us
Average Throughput: 1067.39 TFLOP/s
```

</details>

### 4096x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 4096 * 4096 * 4096
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
Window: 2103.743 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2035 J (avg 967.6 W over window)
SM Clock: avg 1534.2 MHz sd 99.0 MHz min 1470 MHz max 1965 MHz
Power: avg 790.2 W min 240.31 W max 1001.48 W
Temp: avg 42.4 C min 29 C max 45 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.082     1965     240.4       29          none   |================================|
      51.869     1965     240.3       29          none   |================================|
     103.646     1545     240.3       29          none   |=========================       |
     154.269     1545     320.5       38          none   |=========================       |
     205.026     1530     320.5       38          none   |=========================       |
     255.638     1530     398.7       39    SwPowerCap   |=========================       |
     306.329     1530     477.3       39    SwPowerCap   |=========================       |
     356.993     1530     477.3       41    SwPowerCap   |=========================       |
     407.733     1552     555.4       42    SwPowerCap   |=========================       |
     458.470     1552     555.4       42    SwPowerCap   |=========================       |
     509.157     1470     630.8       42    SwPowerCap   |========================        |
     559.891     1470     630.8       42    SwPowerCap   |========================        |
     610.672     1492     703.1       43    SwPowerCap   |========================        |
     661.340     1492     703.1       43    SwPowerCap   |========================        |
     712.021     1507     776.5       43    SwPowerCap   |=========================       |
     762.763     1507     776.5       43    SwPowerCap   |=========================       |
     813.510     1507     851.3       44    SwPowerCap   |=========================       |
     864.261     1507     851.3       44    SwPowerCap   |=========================       |
     914.994     1522     926.5       44    SwPowerCap   |=========================       |
     965.722     1522     926.5       44    SwPowerCap   |=========================       |
    1018.473     1507    1001.5       44    SwPowerCap   |=========================       |
    1071.249     1507    1001.5       44    SwPowerCap   |=========================       |
    1123.084     1507     996.0       44    SwPowerCap   |=========================       |
    1173.884     1507     996.0       44    SwPowerCap   |=========================       |
    1225.719     1507     994.1       45    SwPowerCap   |=========================       |
    1278.666     1507     994.1       45    SwPowerCap   |=========================       |
    1329.485     1507     990.2       45    SwPowerCap   |=========================       |
    1380.569     1507     990.2       45    SwPowerCap   |=========================       |
    1431.348     1507     987.4       45    SwPowerCap   |=========================       |
    1482.440     1507     987.4       45    SwPowerCap   |=========================       |
    1534.232     1507     985.2       45    SwPowerCap   |=========================       |
    1585.215     1507     985.2       45    SwPowerCap   |=========================       |
    1635.923     1515     986.7       45    SwPowerCap   |=========================       |
    1686.764     1515     986.7       45    SwPowerCap   |=========================       |
    1741.536     1507     987.8       45    SwPowerCap   |=========================       |
    1792.418     1507     987.8       45    SwPowerCap   |=========================       |
    1844.038     1507     987.7       45    SwPowerCap   |=========================       |
    1894.801     1507     987.7       45    SwPowerCap   |=========================       |
    1945.584     1507     987.4       45    SwPowerCap   |=========================       |
    1996.383     1507     987.4       45    SwPowerCap   |=========================       |
    2047.078     1507     986.7       45    SwPowerCap   |=========================       |
Average Runtime: 103.672 us
Average Throughput: 1325.71 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Die SMs: 76 / 72, task rows: 8 / 8
Allocated device memory
Initialized device memory
Window: 2084.636 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2032 J (avg 974.9 W over window)
SM Clock: avg 1519.1 MHz sd 105.4 MHz min 1410 MHz max 1965 MHz
Power: avg 794.0 W min 246.094 W max 997.959 W
Temp: avg 44.0 C min 30 C max 48 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.116     1965     246.1       30          none   |================================|
      51.903     1965     246.1       30          none   |================================|
     102.794     1545     328.3       35          none   |=========================       |
     153.567     1545     328.3       35          none   |=========================       |
     204.478     1470     404.6       40    SwPowerCap   |========================        |
     255.037     1470     404.6       40    SwPowerCap   |========================        |
     305.981     1560     481.2       42    SwPowerCap   |=========================       |
     356.618     1560     481.2       42    SwPowerCap   |=========================       |
     407.553     1552     559.0       43    SwPowerCap   |=========================       |
     458.245     1552     559.0       43    SwPowerCap   |=========================       |
     509.119     1410     633.3       44    SwPowerCap   |=======================         |
     559.842     1410     633.3       44    SwPowerCap   |=======================         |
     610.681     1507     702.1       44    SwPowerCap   |=========================       |
     661.334     1507     702.1       44    SwPowerCap   |=========================       |
     712.299     1492     775.3       45    SwPowerCap   |========================        |
     762.890     1492     775.3       45    SwPowerCap   |========================        |
     813.807     1492     850.3       45    SwPowerCap   |========================        |
     864.411     1492     850.3       45    SwPowerCap   |========================        |
     915.190     1507     923.2       45    SwPowerCap   |=========================       |
     965.921     1507     923.2       45    SwPowerCap   |=========================       |
    1016.950     1485     998.0       46    SwPowerCap   |========================        |
    1067.691     1485     998.0       46    SwPowerCap   |========================        |
    1118.675     1485     997.9       46    SwPowerCap   |========================        |
    1169.336     1485     997.9       46    SwPowerCap   |========================        |
    1220.321     1492     992.0       46    SwPowerCap   |========================        |
    1271.070     1492     992.0       46    SwPowerCap   |========================        |
    1322.030     1492     988.4       46    SwPowerCap   |========================        |
    1372.822     1492     988.4       46    SwPowerCap   |========================        |
    1423.692     1492     983.9       46    SwPowerCap   |========================        |
    1474.483     1492     983.9       46    SwPowerCap   |========================        |
    1525.556     1492     980.3       47    SwPowerCap   |========================        |
    1576.348     1492     980.3       47    SwPowerCap   |========================        |
    1626.957     1485     985.7       47    SwPowerCap   |========================        |
    1677.676     1485     985.7       47    SwPowerCap   |========================        |
    1728.557     1492     985.7       47    SwPowerCap   |========================        |
    1779.291     1492     985.7       47    SwPowerCap   |========================        |
    1830.241     1492     984.8       47    SwPowerCap   |========================        |
    1880.989     1492     984.8       47    SwPowerCap   |========================        |
    1932.034     1492     985.2       47    SwPowerCap   |========================        |
    1982.734     1492     985.2       47    SwPowerCap   |========================        |
    2033.740     1485     984.2       48    SwPowerCap   |========================        |
Average Runtime: 104.519 us
Average Throughput: 1314.97 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Die SMs: 74 / 74, task rows: 8 / 8
Allocated device memory
Initialized device memory
Window: 2088.095 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2045 J (avg 979.4 W over window)
SM Clock: avg 1539.6 MHz sd 120.5 MHz min 1485 MHz max 1965 MHz
Power: avg 789.1 W min 250.741 W max 993.063 W
Temp: avg 42.3 C min 28 C max 46 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.137     1965     250.9       28          none   |================================|
      52.105     1965     250.7       28          none   |================================|
     102.915     1965     250.7       28          none   |================================|
     153.852     1530     339.3       38          none   |=========================       |
     204.642     1530     339.3       38          none   |=========================       |
     255.647     1507     415.7       39    SwPowerCap   |=========================       |
     306.529     1507     415.7       39    SwPowerCap   |=========================       |
     357.448     1492     490.7       40    SwPowerCap   |========================        |
     408.413     1560     490.7       40    SwPowerCap   |=========================       |
     459.306     1560     567.4       42    SwPowerCap   |=========================       |
     510.265     1515     567.4       42    SwPowerCap   |=========================       |
     561.141     1515     640.8       42    SwPowerCap   |=========================       |
     612.057     1485     712.6       43    SwPowerCap   |========================        |
     662.904     1485     712.6       43    SwPowerCap   |========================        |
     713.797     1492     786.8       43    SwPowerCap   |========================        |
     764.640     1492     786.8       43    SwPowerCap   |========================        |
     815.534     1515     858.7       44    SwPowerCap   |=========================       |
     866.337     1515     858.7       44    SwPowerCap   |=========================       |
     917.281     1500     932.1       44    SwPowerCap   |========================        |
     968.170     1500     932.1       44    SwPowerCap   |========================        |
    1019.106     1507     991.3       44    SwPowerCap   |=========================       |
    1070.062     1507     991.3       44    SwPowerCap   |=========================       |
    1120.985     1500     993.1       44    SwPowerCap   |========================        |
    1171.914     1500     993.1       44    SwPowerCap   |========================        |
    1222.759     1500     991.7       45    SwPowerCap   |========================        |
    1273.700     1500     991.7       45    SwPowerCap   |========================        |
    1324.471     1500     988.2       45    SwPowerCap   |========================        |
    1375.319     1500     988.2       45    SwPowerCap   |========================        |
    1426.149     1500     985.2       45    SwPowerCap   |========================        |
    1477.046     1500     985.2       45    SwPowerCap   |========================        |
    1527.885     1500     985.2       45    SwPowerCap   |========================        |
    1578.818     1500     985.2       45    SwPowerCap   |========================        |
    1629.577     1500     986.3       45    SwPowerCap   |========================        |
    1681.483     1500     986.3       45    SwPowerCap   |========================        |
    1732.229     1500     986.8       45    SwPowerCap   |========================        |
    1783.171     1500     986.8       45    SwPowerCap   |========================        |
    1833.907     1507     987.6       45    SwPowerCap   |=========================       |
    1884.811     1507     987.6       45    SwPowerCap   |=========================       |
    1935.491     1500     987.8       45    SwPowerCap   |========================        |
    1986.401     1500     987.8       45    SwPowerCap   |========================        |
    2037.166     1500     987.3       46    SwPowerCap   |========================        |
Average Runtime: 103.913 us
Average Throughput: 1322.64 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Die SMs: 76 / 72, task rows: 8 / 8
Allocated device memory
Initialized device memory
Window: 2072.823 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2028 J (avg 978.5 W over window)
SM Clock: avg 1541.9 MHz sd 120.0 MHz min 1492 MHz max 1965 MHz
Power: avg 793.6 W min 249.826 W max 1006.93 W
Temp: avg 50.3 C min 36 C max 53 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.284     1965     249.8       37          none   |================================|
      51.555     1965     280.2       36          none   |================================|
     102.049     1965     280.2       36          none   |================================|
     152.389     1530     364.4       46    SwPowerCap   |=========================       |
     202.674     1530     364.4       46    SwPowerCap   |=========================       |
     252.973     1515     426.0       48    SwPowerCap   |=========================       |
     304.045     1515     426.0       48    SwPowerCap   |=========================       |
     354.209     1552     518.9       49    SwPowerCap   |=========================       |
     404.959     1552     518.9       49    SwPowerCap   |=========================       |
     455.502     1552     581.8       50    SwPowerCap   |=========================       |
     506.187     1552     581.8       50    SwPowerCap   |=========================       |
     556.660     1492     667.8       50    SwPowerCap   |========================        |
     607.169     1492     667.8       50    SwPowerCap   |========================        |
     657.581     1500     727.1       51    SwPowerCap   |========================        |
     708.654     1500     727.1       51    SwPowerCap   |========================        |
     758.960     1500     799.7       51    SwPowerCap   |========================        |
     809.055     1500     799.7       51    SwPowerCap   |========================        |
     859.150     1500     887.7       52    SwPowerCap   |========================        |
     911.049     1500     887.7       52    SwPowerCap   |========================        |
     961.437     1515     963.5       52    SwPowerCap   |=========================       |
    1012.331     1515     963.5       52    SwPowerCap   |=========================       |
    1062.698     1492    1006.9       52    SwPowerCap   |========================        |
    1113.533     1492    1006.9       52    SwPowerCap   |========================        |
    1164.119     1500     996.5       52    SwPowerCap   |========================        |
    1214.884     1500     996.5       52    SwPowerCap   |========================        |
    1265.065     1500     995.7       53    SwPowerCap   |========================        |
    1315.665     1500     995.7       53    SwPowerCap   |========================        |
    1365.764     1500     989.8       53    SwPowerCap   |========================        |
    1416.656     1500     989.8       53    SwPowerCap   |========================        |
    1467.677     1507     987.1       53    SwPowerCap   |=========================       |
    1518.431     1507     987.1       53    SwPowerCap   |=========================       |
    1568.872     1500     988.0       53    SwPowerCap   |========================        |
    1619.174     1500     988.0       53    SwPowerCap   |========================        |
    1669.638     1507     990.2       53    SwPowerCap   |=========================       |
    1720.296     1507     990.2       53    SwPowerCap   |=========================       |
    1770.402     1500     991.1       53    SwPowerCap   |========================        |
    1821.072     1500     991.1       53    SwPowerCap   |========================        |
    1871.542     1500     990.9       53    SwPowerCap   |========================        |
    1921.982     1500     990.9       53    SwPowerCap   |========================        |
    1972.304     1500     990.2       53    SwPowerCap   |========================        |
    2022.434     1500     990.2       53    SwPowerCap   |========================        |
Average Runtime: 102.994 us
Average Throughput: 1334.43 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Die SMs: 74 / 74, task rows: 8 / 8
Allocated device memory
Initialized device memory
Window: 2139.126 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2115 J (avg 989.1 W over window)
SM Clock: avg 1529.1 MHz sd 122.2 MHz min 1470 MHz max 1965 MHz
Power: avg 797.4 W min 255.986 W max 1006.74 W
Temp: avg 43.4 C min 29 C max 47 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.162     1965     256.0       30          none   |================================|
      51.935     1965     275.9       29          none   |================================|
     103.845     1965     275.9       29          none   |================================|
     154.639     1515     361.6       39          none   |=========================       |
     205.424     1515     361.6       39          none   |=========================       |
     256.067     1537     438.5       41    SwPowerCap   |=========================       |
     306.927     1537     438.5       41    SwPowerCap   |=========================       |
     357.628     1537     515.4       42    SwPowerCap   |=========================       |
     408.433     1537     515.4       42    SwPowerCap   |=========================       |
     459.175     1530     594.6       43    SwPowerCap   |=========================       |
     509.988     1530     594.6       43    SwPowerCap   |=========================       |
     561.879     1470     654.6       43    SwPowerCap   |========================        |
     612.782     1470     654.6       43    SwPowerCap   |========================        |
     663.679     1485     735.0       44    SwPowerCap   |========================        |
     714.528     1485     735.0       44    SwPowerCap   |========================        |
     765.365     1485     808.3       44    SwPowerCap   |========================        |
     816.139     1485     808.3       44    SwPowerCap   |========================        |
     866.916     1492     880.3       45    SwPowerCap   |========================        |
     917.741     1492     880.3       45    SwPowerCap   |========================        |
     968.560     1492     953.6       45    SwPowerCap   |========================        |
    1019.364     1492     953.6       45    SwPowerCap   |========================        |
    1070.232     1492    1006.7       45    SwPowerCap   |========================        |
    1121.075     1492    1006.7       45    SwPowerCap   |========================        |
    1171.763     1492     995.1       45    SwPowerCap   |========================        |
    1222.599     1492     995.1       45    SwPowerCap   |========================        |
    1273.253     1492     990.5       45    SwPowerCap   |========================        |
    1324.213     1492     990.5       45    SwPowerCap   |========================        |
    1374.923     1485     987.8       46    SwPowerCap   |========================        |
    1425.933     1485     987.8       46    SwPowerCap   |========================        |
    1476.637     1485     984.5       46    SwPowerCap   |========================        |
    1527.607     1485     984.5       46    SwPowerCap   |========================        |
    1578.329     1492     986.9       46    SwPowerCap   |========================        |
    1630.324     1492     986.9       46    SwPowerCap   |========================        |
    1681.032     1485     987.8       46    SwPowerCap   |========================        |
    1732.011     1485     987.8       46    SwPowerCap   |========================        |
    1782.767     1485     988.3       46    SwPowerCap   |========================        |
    1833.725     1485     989.1       46    SwPowerCap   |========================        |
    1884.506     1485     989.1       46    SwPowerCap   |========================        |
    1935.465     1485     988.8       46    SwPowerCap   |========================        |
    1986.238     1485     988.8       46    SwPowerCap   |========================        |
    2037.308     1485     989.1       47    SwPowerCap   |========================        |
    2088.278     1485     989.1       47    SwPowerCap   |========================        |
Average Runtime: 104.984 us
Average Throughput: 1309.14 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Die SMs: 74 / 74, task rows: 8 / 8
Allocated device memory
Initialized device memory
Window: 2137.742 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2083 J (avg 974.8 W over window)
SM Clock: avg 1519.7 MHz sd 124.2 MHz min 1462 MHz max 1965 MHz
Power: avg 792.9 W min 256.22 W max 1009.33 W
Temp: avg 57.1 C min 43 C max 60 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.118     1965     256.2       44          none   |================================|
      51.756     1965     271.9       43          none   |================================|
     102.710     1965     271.9       43          none   |================================|
     153.479     1500     357.6       53    SwPowerCap   |========================        |
     204.496     1500     357.6       53    SwPowerCap   |========================        |
     255.269     1500     421.6       54    SwPowerCap   |========================        |
     306.231     1500     421.6       54    SwPowerCap   |========================        |
     357.166     1515     505.0       56    SwPowerCap   |=========================       |
     408.112     1515     505.0       56    SwPowerCap   |=========================       |
     458.886     1522     572.7       57    SwPowerCap   |=========================       |
     509.850     1522     572.7       57    SwPowerCap   |=========================       |
     560.628     1462     659.6       57    SwPowerCap   |========================        |
     611.713     1462     659.6       57    SwPowerCap   |========================        |
     662.495     1477     731.8       57    SwPowerCap   |========================        |
     713.500     1477     731.8       57    SwPowerCap   |========================        |
     764.319     1477     788.5       58    SwPowerCap   |========================        |
     815.262     1477     788.5       58    SwPowerCap   |========================        |
     866.047     1477     864.4       58    SwPowerCap   |========================        |
     917.039     1477     864.4       58    SwPowerCap   |========================        |
     967.801     1492     950.6       58    SwPowerCap   |========================        |
    1018.847     1492     950.6       58    SwPowerCap   |========================        |
    1069.617     1485    1009.3       59    SwPowerCap   |========================        |
    1119.659     1485    1009.3       59    SwPowerCap   |========================        |
    1170.478     1477     996.5       59    SwPowerCap   |========================        |
    1221.525     1477     996.5       59    SwPowerCap   |========================        |
    1272.301     1477     994.0       59    SwPowerCap   |========================        |
    1323.321     1477     994.0       59    SwPowerCap   |========================        |
    1374.305     1485     990.0       59    SwPowerCap   |========================        |
    1425.237     1485     990.0       59    SwPowerCap   |========================        |
    1476.011     1485     985.7       59    SwPowerCap   |========================        |
    1527.037     1485     984.1       60    SwPowerCap   |========================        |
    1577.806     1485     984.1       60    SwPowerCap   |========================        |
    1628.833     1485     986.6       60    SwPowerCap   |========================        |
    1679.618     1485     986.6       60    SwPowerCap   |========================        |
    1730.596     1477     987.3       60    SwPowerCap   |========================        |
    1781.359     1477     987.3       60    SwPowerCap   |========================        |
    1832.299     1477     986.5       60    SwPowerCap   |========================        |
    1883.040     1477     986.5       60    SwPowerCap   |========================        |
    1934.043     1477     986.7       60    SwPowerCap   |========================        |
    1984.818     1477     986.7       60    SwPowerCap   |========================        |
    2035.847     1477     984.9       60    SwPowerCap   |========================        |
    2086.609     1477     984.9       60    SwPowerCap   |========================        |
Average Runtime: 105.238 us
Average Throughput: 1305.98 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Die SMs: 74 / 74, task rows: 8 / 8
Allocated device memory
Initialized device memory
Window: 2082.856 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2035 J (avg 977.1 W over window)
SM Clock: avg 1542.8 MHz sd 96.5 MHz min 1492 MHz max 1965 MHz
Power: avg 795.7 W min 255.957 W max 997.631 W
Temp: avg 49.2 C min 35 C max 52 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.091     1965     256.0       35          none   |================================|
      51.463     1965     256.0       35          none   |================================|
     102.285     1552     333.4       45          none   |=========================       |
     153.088     1552     333.4       45          none   |=========================       |
     203.925     1522     409.4       46    SwPowerCap   |=========================       |
     254.706     1522     409.4       46    SwPowerCap   |=========================       |
     305.602     1537     485.8       48    SwPowerCap   |=========================       |
     356.588     1537     485.8       48    SwPowerCap   |=========================       |
     407.443     1537     561.7       49    SwPowerCap   |=========================       |
     458.308     1537     561.7       49    SwPowerCap   |=========================       |
     509.068     1500     636.0       49    SwPowerCap   |========================        |
     559.802     1500     636.0       49    SwPowerCap   |========================        |
     610.616     1515     706.0       49    SwPowerCap   |=========================       |
     661.425     1515     706.0       49    SwPowerCap   |=========================       |
     712.216     1515     777.7       50    SwPowerCap   |=========================       |
     763.066     1515     777.7       50    SwPowerCap   |=========================       |
     813.760     1522     838.8       50    SwPowerCap   |=========================       |
     864.508     1522     838.8       50    SwPowerCap   |=========================       |
     915.218     1515     923.5       50    SwPowerCap   |=========================       |
     965.915     1515     923.5       50    SwPowerCap   |=========================       |
    1016.700     1530     997.6       51    SwPowerCap   |=========================       |
    1067.435     1530     997.6       51    SwPowerCap   |=========================       |
    1118.317     1515     997.1       51    SwPowerCap   |=========================       |
    1169.005     1515     997.1       51    SwPowerCap   |=========================       |
    1219.989     1515     991.4       51    SwPowerCap   |=========================       |
    1270.715     1515     991.4       51    SwPowerCap   |=========================       |
    1321.743     1515     989.2       51    SwPowerCap   |=========================       |
    1372.493     1515     989.2       51    SwPowerCap   |=========================       |
    1423.556     1530     985.1       51    SwPowerCap   |=========================       |
    1474.297     1530     985.1       51    SwPowerCap   |=========================       |
    1524.360     1530     983.0       51    SwPowerCap   |=========================       |
    1575.027     1530     983.0       51    SwPowerCap   |=========================       |
    1626.123     1492     986.8       52    SwPowerCap   |========================        |
    1676.743     1492     986.8       52    SwPowerCap   |========================        |
    1727.734     1530     986.9       51    SwPowerCap   |=========================       |
    1778.405     1530     986.9       51    SwPowerCap   |=========================       |
    1829.274     1515     986.8       51    SwPowerCap   |=========================       |
    1879.939     1515     986.8       51    SwPowerCap   |=========================       |
    1930.840     1515     986.1       51    SwPowerCap   |=========================       |
    1981.439     1515     986.1       51    SwPowerCap   |=========================       |
    2032.415     1522     985.1       52    SwPowerCap   |=========================       |
Average Runtime: 103.346 us
Average Throughput: 1329.89 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
Window: 2076.049 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2022 J (avg 974.2 W over window)
SM Clock: avg 1550.1 MHz sd 97.3 MHz min 1492 MHz max 1965 MHz
Power: avg 797.4 W min 251.452 W max 1004.5 W
Temp: avg 48.9 C min 35 C max 52 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.243     1965     251.5       35          none   |================================|
      51.617     1965     251.5       35          none   |================================|
     101.896     1605     334.7       44          none   |==========================      |
     152.496     1605     334.7       44          none   |==========================      |
     203.536     1560     403.0       46    SwPowerCap   |=========================       |
     253.787     1560     403.0       46    SwPowerCap   |=========================       |
     303.998     1575     492.2       47    SwPowerCap   |==========================      |
     354.913     1575     492.2       47    SwPowerCap   |==========================      |
     405.872     1560     569.0       47    SwPowerCap   |=========================       |
     456.285     1560     569.0       47    SwPowerCap   |=========================       |
     506.899     1492     631.0       48    SwPowerCap   |========================        |
     557.349     1492     631.0       48    SwPowerCap   |========================        |
     608.085     1515     712.2       49    SwPowerCap   |=========================       |
     658.436     1515     712.2       49    SwPowerCap   |=========================       |
     709.257     1515     785.0       49    SwPowerCap   |=========================       |
     759.554     1515     785.0       49    SwPowerCap   |=========================       |
     810.285     1522     857.0       50    SwPowerCap   |=========================       |
     861.416     1522     857.0       50    SwPowerCap   |=========================       |
     911.799     1522     931.2       50    SwPowerCap   |=========================       |
     961.962     1522     931.2       50    SwPowerCap   |=========================       |
    1012.797     1522    1004.5       50    SwPowerCap   |=========================       |
    1063.281     1522    1004.5       50    SwPowerCap   |=========================       |
    1113.911     1515     994.7       51    SwPowerCap   |=========================       |
    1164.822     1515     994.7       51    SwPowerCap   |=========================       |
    1215.800     1522     989.3       51    SwPowerCap   |=========================       |
    1266.096     1522     989.3       51    SwPowerCap   |=========================       |
    1316.283     1522     985.7       51    SwPowerCap   |=========================       |
    1367.347     1522     985.7       51    SwPowerCap   |=========================       |
    1418.344     1522     984.1       51    SwPowerCap   |=========================       |
    1468.640     1522     984.1       51    SwPowerCap   |=========================       |
    1519.700     1515     985.0       51    SwPowerCap   |=========================       |
    1570.275     1515     985.0       51    SwPowerCap   |=========================       |
    1620.370     1515     985.3       51    SwPowerCap   |=========================       |
    1670.617     1515     985.3       51    SwPowerCap   |=========================       |
    1721.150     1515     986.4       52    SwPowerCap   |=========================       |
    1771.342     1515     986.4       52    SwPowerCap   |=========================       |
    1821.971     1522     986.5       52    SwPowerCap   |=========================       |
    1872.871     1522     986.5       52    SwPowerCap   |=========================       |
    1923.720     1515     985.9       52    SwPowerCap   |=========================       |
    1973.871     1515     985.9       52    SwPowerCap   |=========================       |
    2024.860     1522     985.8       52    SwPowerCap   |=========================       |
Average Runtime: 102.796 us
Average Throughput: 1337.01 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
Window: 2087.862 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2039 J (avg 976.7 W over window)
SM Clock: avg 1534.7 MHz sd 145.9 MHz min 1365 MHz max 1965 MHz
Power: avg 789.5 W min 248.285 W max 1000.11 W
Temp: avg 41.1 C min 28 C max 45 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.161     1965     248.3       28          none   |================================|
      51.591     1965     248.3       28          none   |================================|
     102.685     1965     318.0       28          none   |================================|
     153.626     1965     318.0       28          none   |================================|
     204.531     1492     379.9       38    SwPowerCap   |========================        |
     255.492     1492     379.9       38    SwPowerCap   |========================        |
     306.367     1545     470.4       39    SwPowerCap   |=========================       |
     357.238     1545     470.4       39    SwPowerCap   |=========================       |
     408.131     1545     549.0       40    SwPowerCap   |=========================       |
     461.100     1545     549.0       40    SwPowerCap   |=========================       |
     511.862     1365     623.0       41    SwPowerCap   |======================          |
     562.728     1365     623.0       41    SwPowerCap   |======================          |
     613.541     1492     694.2       41    SwPowerCap   |========================        |
     664.389     1492     694.2       41    SwPowerCap   |========================        |
     715.186     1500     767.3       42    SwPowerCap   |========================        |
     766.001     1500     767.3       42    SwPowerCap   |========================        |
     816.857     1492     841.0       42    SwPowerCap   |========================        |
     867.677     1500     841.0       42    SwPowerCap   |========================        |
     918.513     1500     915.5       43    SwPowerCap   |========================        |
     969.304     1432     915.5       43    SwPowerCap   |=======================         |
    1020.232     1432     975.5       43    SwPowerCap   |=======================         |
    1070.980     1492    1000.1       43    SwPowerCap   |========================        |
    1122.007     1492    1000.1       43    SwPowerCap   |========================        |
    1172.882     1500     991.7       43    SwPowerCap   |========================        |
    1223.731     1500     991.7       43    SwPowerCap   |========================        |
    1274.587     1462     990.3       44    SwPowerCap   |========================        |
    1325.434     1462     990.3       44    SwPowerCap   |========================        |
    1376.325     1500     987.1       44    SwPowerCap   |========================        |
    1427.152     1500     987.1       44    SwPowerCap   |========================        |
    1478.061     1492     983.6       44    SwPowerCap   |========================        |
    1528.817     1492     983.6       44    SwPowerCap   |========================        |
    1579.653     1500     987.8       44    SwPowerCap   |========================        |
    1630.429     1500     987.8       44    SwPowerCap   |========================        |
    1681.255     1492     987.9       44    SwPowerCap   |========================        |
    1732.076     1492     987.9       44    SwPowerCap   |========================        |
    1782.917     1492     987.8       44    SwPowerCap   |========================        |
    1833.727     1492     987.8       44    SwPowerCap   |========================        |
    1884.491     1492     987.0       45    SwPowerCap   |========================        |
    1935.327     1492     987.0       45    SwPowerCap   |========================        |
    1986.100     1492     986.8       45    SwPowerCap   |========================        |
    2036.948     1492     986.8       45    SwPowerCap   |========================        |
Average Runtime: 105.279 us
Average Throughput: 1305.48 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
Window: 2142.865 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2082 J (avg 971.9 W over window)
SM Clock: avg 1525.5 MHz sd 123.5 MHz min 1432 MHz max 1965 MHz
Power: avg 792.3 W min 251.429 W max 1005.31 W
Temp: avg 43.1 C min 30 C max 46 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.120     1965     251.4       30          none   |================================|
      51.925     1965     261.0       30          none   |================================|
     102.952     1965     261.0       30          none   |================================|
     153.787     1507     342.9       39    SwPowerCap   |=========================       |
     204.750     1507     342.9       39    SwPowerCap   |=========================       |
     255.480     1522     427.3       40    SwPowerCap   |=========================       |
     306.442     1522     427.3       40    SwPowerCap   |=========================       |
     357.111     1522     494.2       42    SwPowerCap   |=========================       |
     408.143     1522     494.2       42    SwPowerCap   |=========================       |
     458.828     1537     584.8       42    SwPowerCap   |=========================       |
     509.818     1537     584.8       42    SwPowerCap   |=========================       |
     560.559     1432     652.1       43    SwPowerCap   |=======================         |
     611.502     1432     652.1       43    SwPowerCap   |=======================         |
     662.254     1485     727.1       43    SwPowerCap   |========================        |
     713.260     1485     727.1       43    SwPowerCap   |========================        |
     764.011     1485     787.8       44    SwPowerCap   |========================        |
     814.962     1485     787.8       44    SwPowerCap   |========================        |
     865.667     1485     871.4       44    SwPowerCap   |========================        |
     916.511     1500     871.4       44    SwPowerCap   |========================        |
     967.224     1500     947.6       45    SwPowerCap   |========================        |
    1018.244     1485    1005.3       45    SwPowerCap   |========================        |
    1069.013     1485    1005.3       45    SwPowerCap   |========================        |
    1120.063     1485     999.5       45    SwPowerCap   |========================        |
    1171.001     1485     999.5       45    SwPowerCap   |========================        |
    1222.009     1492     994.9       45    SwPowerCap   |========================        |
    1272.788     1492     994.9       45    SwPowerCap   |========================        |
    1323.863     1485     987.5       45    SwPowerCap   |========================        |
    1378.783     1485     987.5       45    SwPowerCap   |========================        |
    1429.683     1492     983.0       45    SwPowerCap   |========================        |
    1480.610     1492     983.0       45    SwPowerCap   |========================        |
    1531.469     1492     987.3       46    SwPowerCap   |========================        |
    1582.389     1492     987.3       46    SwPowerCap   |========================        |
    1633.199     1485     988.5       46    SwPowerCap   |========================        |
    1684.205     1485     988.5       46    SwPowerCap   |========================        |
    1735.013     1485     987.6       46    SwPowerCap   |========================        |
    1785.872     1485     987.6       46    SwPowerCap   |========================        |
    1837.787     1485     986.8       46    SwPowerCap   |========================        |
    1888.522     1485     986.8       46    SwPowerCap   |========================        |
    1939.388     1485     984.9       46    SwPowerCap   |========================        |
    1990.222     1485     984.9       46    SwPowerCap   |========================        |
    2041.146     1485     985.4       46    SwPowerCap   |========================        |
    2092.014     1485     985.4       46    SwPowerCap   |========================        |
Average Runtime: 105.522 us
Average Throughput: 1302.47 TFLOP/s
```

</details>

### 8192x8192x8192

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 8192 * 8192
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3899.243 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3814 J (avg 978.2 W over window)
SM Clock: avg 1344.7 MHz sd 103.2 MHz min 1290 MHz max 1965 MHz
Power: avg 884.3 W min 243.759 W max 1013.34 W
Temp: avg 45.2 C min 31 C max 47 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.128     1965     243.8       34          none   |================================|
      55.826     1965     243.8       31          none   |================================|
     107.739     1365     318.2       39          none   |======================          |
     158.467     1365     318.2       39          none   |======================          |
     209.192     1380     394.8       41    SwPowerCap   |======================          |
     259.916     1380     394.8       41    SwPowerCap   |======================          |
     312.595     1357     475.3       43    SwPowerCap   |======================          |
     363.348     1357     475.3       43    SwPowerCap   |======================          |
     414.031     1350     570.3       43    SwPowerCap   |======================          |
     464.812     1350     570.3       43    SwPowerCap   |======================          |
     515.582     1290     628.3       43    SwPowerCap   |=====================           |
     566.469     1290     628.3       43    SwPowerCap   |=====================           |
     618.302     1327     706.5       44    SwPowerCap   |======================          |
     669.068     1327     706.5       44    SwPowerCap   |======================          |
     725.922     1312     775.0       44    SwPowerCap   |=====================           |
     776.752     1312     775.0       44    SwPowerCap   |=====================           |
     829.659     1335     849.2       45    SwPowerCap   |======================          |
     880.376     1335     849.2       45    SwPowerCap   |======================          |
     934.190     1335     939.6       45    SwPowerCap   |======================          |
     985.093     1335     939.6       45    SwPowerCap   |======================          |
    1035.742     1320    1013.3       45    SwPowerCap   |=====================           |
    1086.574     1320    1013.3       45    SwPowerCap   |=====================           |
    1137.266     1312     999.8       45    SwPowerCap   |=====================           |
    1188.128     1312     999.8       45    SwPowerCap   |=====================           |
    1238.895     1327     996.6       45    SwPowerCap   |======================          |
    1289.759     1327     996.6       45    SwPowerCap   |======================          |
    1340.462     1327     990.2       46    SwPowerCap   |======================          |
    1391.422     1327     990.2       46    SwPowerCap   |======================          |
    1442.098     1327     985.8       46    SwPowerCap   |======================          |
    1493.016     1327     985.8       46    SwPowerCap   |======================          |
    1543.686     1327     985.7       46    SwPowerCap   |======================          |
    1594.682     1327     985.7       46    SwPowerCap   |======================          |
    1645.361     1327     988.7       46    SwPowerCap   |======================          |
    1696.270     1327     988.7       46    SwPowerCap   |======================          |
    1747.005     1335     989.1       46    SwPowerCap   |======================          |
    1797.935     1335     989.1       46    SwPowerCap   |======================          |
    1851.646     1327     989.0       46    SwPowerCap   |======================          |
    1902.528     1335     989.0       46    SwPowerCap   |======================          |
    1953.213     1335     989.1       46    SwPowerCap   |======================          |
    2004.079     1342     989.1       46    SwPowerCap   |======================          |
    2054.706     1342     988.6       46    SwPowerCap   |======================          |
    2105.562     1312     988.0       46    SwPowerCap   |=====================           |
    2156.246     1312     988.0       46    SwPowerCap   |=====================           |
    2206.983     1312     989.0       46    SwPowerCap   |=====================           |
    2257.890     1312     989.0       46    SwPowerCap   |=====================           |
    2309.766     1312     989.6       46    SwPowerCap   |=====================           |
    2363.646     1312     989.6       46    SwPowerCap   |=====================           |
    2415.346     1312     989.3       46    SwPowerCap   |=====================           |
    2468.207     1312     989.3       46    SwPowerCap   |=====================           |
    2520.220     1335     989.5       46    SwPowerCap   |======================          |
    2571.165     1335     989.5       46    SwPowerCap   |======================          |
    2623.971     1327     988.7       46    SwPowerCap   |======================          |
    2674.781     1327     988.7       46    SwPowerCap   |======================          |
    2727.618     1327     988.3       47    SwPowerCap   |======================          |
    2778.410     1327     988.3       47    SwPowerCap   |======================          |
    2829.253     1327     988.1       47    SwPowerCap   |======================          |
    2879.983     1327     988.1       47    SwPowerCap   |======================          |
    2930.769     1327     987.7       47    SwPowerCap   |======================          |
    2981.578     1327     987.7       47    SwPowerCap   |======================          |
    3032.413     1312     986.1       47    SwPowerCap   |=====================           |
    3083.244     1312     986.1       47    SwPowerCap   |=====================           |
    3134.043     1312     986.3       47    SwPowerCap   |=====================           |
    3184.790     1312     986.3       47    SwPowerCap   |=====================           |
    3235.529     1312     985.2       47    SwPowerCap   |=====================           |
    3286.352     1312     985.2       47    SwPowerCap   |=====================           |
    3337.027     1342     986.3       47    SwPowerCap   |======================          |
    3387.797     1342     986.3       47    SwPowerCap   |======================          |
    3438.506     1327     986.4       47    SwPowerCap   |======================          |
    3489.312     1327     986.4       47    SwPowerCap   |======================          |
    3540.188     1327     986.2       47    SwPowerCap   |======================          |
    3590.980     1327     986.2       47    SwPowerCap   |======================          |
    3641.736     1327     986.5       47    SwPowerCap   |======================          |
    3692.458     1327     986.5       47    SwPowerCap   |======================          |
    3743.243     1327     986.6       47    SwPowerCap   |======================          |
    3794.933     1327     986.6       47    SwPowerCap   |======================          |
    3848.786     1327     986.4       47    SwPowerCap   |======================          |
Average Runtime: 775.888 us
Average Throughput: 1417.1 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 4064.246 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3913 J (avg 962.8 W over window)
SM Clock: avg 1324.1 MHz sd 145.6 MHz min 1140 MHz max 1965 MHz
Power: avg 878.8 W min 248.272 W max 995.223 W
Temp: avg 47.2 C min 32 C max 50 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.180     1965     248.3       32          none   |================================|
      51.276     1965     248.3       32          none   |================================|
     102.133     1590     282.4       32          none   |==========================      |
     152.810     1590     282.4       32          none   |==========================      |
     203.632     1312     362.1       41    SwPowerCap   |=====================           |
     254.313     1305     362.1       41    SwPowerCap   |=====================           |
     305.186     1305     440.9       42    SwPowerCap   |=====================           |
     355.853     1237     440.9       42    SwPowerCap   |====================            |
     406.813     1237     513.3       44    SwPowerCap   |====================            |
     457.491     1440     587.8       44    SwPowerCap   |=======================         |
     508.433     1440     587.8       45    SwPowerCap   |=======================         |
     559.100     1245     665.5       46    SwPowerCap   |====================            |
     609.995     1245     665.5       46    SwPowerCap   |====================            |
     660.669     1470     740.6       46    SwPowerCap   |========================        |
     711.523     1470     740.6       46    SwPowerCap   |========================        |
     762.195     1170     808.4       47    SwPowerCap   |===================             |
     813.001     1170     808.4       47    SwPowerCap   |===================             |
     863.669     1200     882.5       47    SwPowerCap   |====================            |
     914.557     1200     882.5       47    SwPowerCap   |====================            |
     965.229     1245     953.1       47    SwPowerCap   |====================            |
    1016.229     1245     953.1       47    SwPowerCap   |====================            |
    1066.935     1477     991.5       47    SwPowerCap   |========================        |
    1117.832     1477     991.5       47    SwPowerCap   |========================        |
    1168.617     1260     995.2       48    SwPowerCap   |=====================           |
    1219.455     1260     995.2       48    SwPowerCap   |=====================           |
    1270.124     1297     980.2       48    SwPowerCap   |=====================           |
    1320.990     1297     980.2       48    SwPowerCap   |=====================           |
    1371.679     1432     985.8       48    SwPowerCap   |=======================         |
    1422.665     1432     985.8       48    SwPowerCap   |=======================         |
    1473.315     1207     982.1       48    SwPowerCap   |====================            |
    1524.274     1207     982.1       48    SwPowerCap   |====================            |
    1574.949     1185     974.7       48    SwPowerCap   |===================             |
    1625.863     1185     974.7       48    SwPowerCap   |===================             |
    1676.553     1252     970.1       48    SwPowerCap   |====================            |
    1727.447     1252     970.1       48    SwPowerCap   |====================            |
    1778.146     1417     976.9       48    SwPowerCap   |=======================         |
    1828.936     1417     976.9       48    SwPowerCap   |=======================         |
    1879.615     1252     979.0       48    SwPowerCap   |====================            |
    1930.429     1252     979.0       48    SwPowerCap   |====================            |
    1981.188     1237     975.8       49    SwPowerCap   |====================            |
    2032.035     1237     975.8       49    SwPowerCap   |====================            |
    2082.799     1395     980.8       48    SwPowerCap   |=======================         |
    2133.555     1395     980.8       48    SwPowerCap   |=======================         |
    2184.412     1440     966.4       49    SwPowerCap   |=======================         |
    2235.140     1440     966.4       49    SwPowerCap   |=======================         |
    2285.915     1237     976.8       49    SwPowerCap   |====================            |
    2336.669     1237     976.8       49    SwPowerCap   |====================            |
    2387.500     1365     974.0       48    SwPowerCap   |======================          |
    2438.373     1365     974.0       48    SwPowerCap   |======================          |
    2489.193     1342     972.6       49    SwPowerCap   |======================          |
    2539.973     1342     972.6       49    SwPowerCap   |======================          |
    2590.751     1275     979.3       50    SwPowerCap   |=====================           |
    2641.553     1275     979.3       50    SwPowerCap   |=====================           |
    2692.310     1440     981.1       49    SwPowerCap   |=======================         |
    2743.126     1440     981.1       49    SwPowerCap   |=======================         |
    2793.804     1402     976.3       49    SwPowerCap   |=======================         |
    2844.639     1402     976.3       49    SwPowerCap   |=======================         |
    2895.375     1237     978.1       50    SwPowerCap   |====================            |
    2946.189     1237     978.1       50    SwPowerCap   |====================            |
    2996.995     1357     978.4       49    SwPowerCap   |======================          |
    3047.823     1357     978.4       49    SwPowerCap   |======================          |
    3098.688     1290     985.8       50    SwPowerCap   |=====================           |
    3149.617     1290     985.8       50    SwPowerCap   |=====================           |
    3200.437     1207     986.1       50    SwPowerCap   |====================            |
    3251.140     1207     986.1       50    SwPowerCap   |====================            |
    3301.950     1275     986.0       49    SwPowerCap   |=====================           |
    3352.626     1275     986.0       49    SwPowerCap   |=====================           |
    3403.520     1207     985.6       49    SwPowerCap   |====================            |
    3454.201     1207     985.6       49    SwPowerCap   |====================            |
    3505.155     1305     985.0       49    SwPowerCap   |=====================           |
    3555.799     1305     985.0       49    SwPowerCap   |=====================           |
    3607.765     1297     981.5       50    SwPowerCap   |=====================           |
    3658.368     1455     981.5       50    SwPowerCap   |========================        |
    3709.233     1455     988.5       50    SwPowerCap   |========================        |
    3759.911     1140     985.7       50    SwPowerCap   |===================             |
    3810.704     1140     985.7       50    SwPowerCap   |===================             |
    3861.315     1170     979.9       49    SwPowerCap   |===================             |
    3912.166     1170     979.9       49    SwPowerCap   |===================             |
    3962.826     1237     980.7       49    SwPowerCap   |====================            |
    4013.757     1237     980.7       49    SwPowerCap   |====================            |
Average Runtime: 808.612 us
Average Throughput: 1359.75 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 3821.488 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3760 J (avg 984.1 W over window)
SM Clock: avg 1367.4 MHz sd 122.7 MHz min 1305 MHz max 1965 MHz
Power: avg 883.2 W min 252.162 W max 1012.35 W
Temp: avg 45.5 C min 31 C max 48 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.161     1965     252.2       31          none   |================================|
      51.078     1965     264.4       31          none   |================================|
     102.149     1965     264.4       31          none   |================================|
     152.945     1357     352.4       41    SwPowerCap   |======================          |
     204.016     1357     352.4       41    SwPowerCap   |======================          |
     254.811     1380     428.2       42    SwPowerCap   |======================          |
     304.913     1380     428.2       42    SwPowerCap   |======================          |
     355.611     1372     505.2       43    SwPowerCap   |======================          |
     406.580     1372     505.2       43    SwPowerCap   |======================          |
     458.385     1357     584.1       44    SwPowerCap   |======================          |
     509.452     1357     584.1       44    SwPowerCap   |======================          |
     560.223     1305     649.0       44    SwPowerCap   |=====================           |
     611.270     1305     649.0       44    SwPowerCap   |=====================           |
     662.049     1327     719.3       44    SwPowerCap   |======================          |
     712.964     1327     719.3       44    SwPowerCap   |======================          |
     763.729     1335     801.6       45    SwPowerCap   |======================          |
     814.617     1335     801.6       45    SwPowerCap   |======================          |
     865.408     1335     875.3       45    SwPowerCap   |======================          |
     916.331     1335     875.3       45    SwPowerCap   |======================          |
     967.113     1357     949.2       45    SwPowerCap   |======================          |
    1018.176     1357     949.2       45    SwPowerCap   |======================          |
    1068.920     1357    1012.3       46    SwPowerCap   |======================          |
    1119.949     1357    1012.3       46    SwPowerCap   |======================          |
    1172.764     1357     999.2       46    SwPowerCap   |======================          |
    1223.796     1342     996.2       46    SwPowerCap   |======================          |
    1274.628     1342     996.2       46    SwPowerCap   |======================          |
    1325.602     1357     993.8       46    SwPowerCap   |======================          |
    1376.466     1357     993.8       46    SwPowerCap   |======================          |
    1427.430     1357     989.7       46    SwPowerCap   |======================          |
    1478.284     1357     989.7       46    SwPowerCap   |======================          |
    1529.223     1335     990.9       46    SwPowerCap   |======================          |
    1580.070     1335     990.9       46    SwPowerCap   |======================          |
    1630.969     1335     992.6       46    SwPowerCap   |======================          |
    1681.793     1335     992.6       46    SwPowerCap   |======================          |
    1732.722     1335     994.7       46    SwPowerCap   |======================          |
    1783.620     1335     994.7       46    SwPowerCap   |======================          |
    1834.547     1335     994.9       47    SwPowerCap   |======================          |
    1885.427     1335     994.9       47    SwPowerCap   |======================          |
    1936.311     1335     994.5       47    SwPowerCap   |======================          |
    1987.242     1335     994.5       47    SwPowerCap   |======================          |
    2038.262     1350     994.6       47    SwPowerCap   |======================          |
    2089.158     1350     994.6       47    SwPowerCap   |======================          |
    2140.122     1335     994.3       47    SwPowerCap   |======================          |
    2191.052     1335     994.3       47    SwPowerCap   |======================          |
    2241.945     1335     995.1       47    SwPowerCap   |======================          |
    2292.856     1335     995.1       47    SwPowerCap   |======================          |
    2343.763     1335     995.3       47    SwPowerCap   |======================          |
    2394.648     1335     995.3       47    SwPowerCap   |======================          |
    2445.546     1350     994.8       47    SwPowerCap   |======================          |
    2496.459     1350     994.8       47    SwPowerCap   |======================          |
    2547.419     1335     994.8       47    SwPowerCap   |======================          |
    2598.286     1335     994.8       47    SwPowerCap   |======================          |
    2649.251     1350     995.5       47    SwPowerCap   |======================          |
    2700.124     1350     995.5       47    SwPowerCap   |======================          |
    2751.098     1335     994.8       47    SwPowerCap   |======================          |
    2801.994     1335     994.8       47    SwPowerCap   |======================          |
    2852.941     1350     994.4       47    SwPowerCap   |======================          |
    2903.870     1350     994.4       47    SwPowerCap   |======================          |
    2954.728     1335     994.5       47    SwPowerCap   |======================          |
    3005.607     1335     994.5       47    SwPowerCap   |======================          |
    3056.646     1335     994.2       47    SwPowerCap   |======================          |
    3107.555     1335     994.2       47    SwPowerCap   |======================          |
    3159.543     1350     995.3       48    SwPowerCap   |======================          |
    3210.444     1350     995.3       48    SwPowerCap   |======================          |
    3261.444     1335     995.0       47    SwPowerCap   |======================          |
    3312.270     1335     995.0       47    SwPowerCap   |======================          |
    3363.162     1335     994.9       48    SwPowerCap   |======================          |
    3414.061     1335     994.9       48    SwPowerCap   |======================          |
    3465.019     1335     995.1       48    SwPowerCap   |======================          |
    3515.963     1335     995.1       48    SwPowerCap   |======================          |
    3566.922     1335     993.7       48    SwPowerCap   |======================          |
    3617.811     1335     993.7       48    SwPowerCap   |======================          |
    3668.739     1335     993.8       48    SwPowerCap   |======================          |
    3719.594     1335     993.8       48    SwPowerCap   |======================          |
    3770.550     1335     993.5       48    SwPowerCap   |======================          |
Average Runtime: 764.522 us
Average Throughput: 1438.17 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 3898.217 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3806 J (avg 976.4 W over window)
SM Clock: avg 1427.3 MHz sd 112.5 MHz min 1357 MHz max 1965 MHz
Power: avg 883.7 W min 252.289 W max 1014.83 W
Temp: avg 53.8 C min 39 C max 56 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.137     1965     252.3       39          none   |================================|
      51.728     1965     285.7       39          none   |================================|
     101.878     1965     285.7       39          none   |================================|
     152.986     1410     354.6       48    SwPowerCap   |=======================         |
     203.483     1410     354.6       48    SwPowerCap   |=======================         |
     253.760     1455     429.8       50    SwPowerCap   |========================        |
     304.368     1455     429.8       50    SwPowerCap   |========================        |
     354.660     1462     510.4       51    SwPowerCap   |========================        |
     405.228     1462     510.4       51    SwPowerCap   |========================        |
     455.815     1425     585.9       52    SwPowerCap   |=======================         |
     505.977     1425     585.9       52    SwPowerCap   |=======================         |
     556.213     1410     665.1       52    SwPowerCap   |=======================         |
     606.671     1410     665.1       52    SwPowerCap   |=======================         |
     656.900     1380     735.5       52    SwPowerCap   |======================          |
     706.966     1380     735.5       52    SwPowerCap   |======================          |
     757.265     1410     807.8       53    SwPowerCap   |=======================         |
     808.073     1410     807.8       53    SwPowerCap   |=======================         |
     858.443     1395     883.8       53    SwPowerCap   |=======================         |
     909.166     1395     883.8       53    SwPowerCap   |=======================         |
     959.329     1372     955.7       53    SwPowerCap   |======================          |
    1009.639     1372     955.7       53    SwPowerCap   |======================          |
    1060.563     1410    1014.8       54    SwPowerCap   |=======================         |
    1110.649     1410    1014.8       54    SwPowerCap   |=======================         |
    1160.749     1462    1001.3       54    SwPowerCap   |========================        |
    1211.650     1462    1001.3       54    SwPowerCap   |========================        |
    1261.977     1357    1001.4       55    SwPowerCap   |======================          |
    1312.953     1357    1001.4       55    SwPowerCap   |======================          |
    1363.273     1410     997.4       55    SwPowerCap   |=======================         |
    1413.522     1410     997.4       55    SwPowerCap   |=======================         |
    1464.190     1395     993.9       55    SwPowerCap   |=======================         |
    1514.697     1395     993.9       55    SwPowerCap   |=======================         |
    1564.942     1357     990.2       55    SwPowerCap   |======================          |
    1615.905     1357     990.2       55    SwPowerCap   |======================          |
    1666.021     1440     990.7       55    SwPowerCap   |=======================         |
    1716.474     1440     990.7       55    SwPowerCap   |=======================         |
    1766.800     1387     991.0       55    SwPowerCap   |=======================         |
    1817.757     1387     991.0       55    SwPowerCap   |=======================         |
    1868.017     1447     987.4       55    SwPowerCap   |========================        |
    1918.667     1447     987.4       55    SwPowerCap   |========================        |
    1968.782     1410     987.0       55    SwPowerCap   |=======================         |
    2018.936     1410     987.0       55    SwPowerCap   |=======================         |
    2069.192     1432     989.8       56    SwPowerCap   |=======================         |
    2119.855     1432     989.8       56    SwPowerCap   |=======================         |
    2170.113     1410     988.3       55    SwPowerCap   |=======================         |
    2220.917     1410     988.3       55    SwPowerCap   |=======================         |
    2271.351     1395     985.1       55    SwPowerCap   |=======================         |
    2321.594     1395     985.1       55    SwPowerCap   |=======================         |
    2371.929     1425     982.7       55    SwPowerCap   |=======================         |
    2423.095     1425     982.7       55    SwPowerCap   |=======================         |
    2474.079     1357     983.8       56    SwPowerCap   |======================          |
    2525.015     1357     983.8       56    SwPowerCap   |======================          |
    2575.581     1357     984.0       55    SwPowerCap   |======================          |
    2628.234     1357     984.0       55    SwPowerCap   |======================          |
    2678.727     1357     985.7       56    SwPowerCap   |======================          |
    2729.801     1357     985.7       56    SwPowerCap   |======================          |
    2780.403     1372     984.0       55    SwPowerCap   |======================          |
    2831.261     1372     984.0       55    SwPowerCap   |======================          |
    2881.957     1357     986.1       55    SwPowerCap   |======================          |
    2932.973     1357     986.1       55    SwPowerCap   |======================          |
    2984.082     1387     986.4       55    SwPowerCap   |=======================         |
    3035.134     1417     986.4       55    SwPowerCap   |=======================         |
    3085.317     1417     985.0       56    SwPowerCap   |=======================         |
    3136.001     1410     985.0       56    SwPowerCap   |=======================         |
    3186.346     1410     985.6       56    SwPowerCap   |=======================         |
    3236.876     1440     985.6       56    SwPowerCap   |=======================         |
    3287.942     1440     984.1       56    SwPowerCap   |=======================         |
    3338.834     1447     981.9       56    SwPowerCap   |========================        |
    3389.809     1447     981.9       56    SwPowerCap   |========================        |
    3440.818     1387     981.3       56    SwPowerCap   |=======================         |
    3492.006     1387     981.3       56    SwPowerCap   |=======================         |
    3542.904     1410     983.9       56    SwPowerCap   |=======================         |
    3593.452     1410     983.9       56    SwPowerCap   |=======================         |
    3643.646     1432     984.5       56    SwPowerCap   |=======================         |
    3694.177     1432     984.5       56    SwPowerCap   |=======================         |
    3745.295     1417     984.1       56    SwPowerCap   |=======================         |
    3795.500     1417     984.1       56    SwPowerCap   |=======================         |
    3846.924     1387     986.4       56    SwPowerCap   |=======================         |
Average Runtime: 779.494 us
Average Throughput: 1410.55 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 3938.706 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3917 J (avg 994.5 W over window)
SM Clock: avg 1311.7 MHz sd 118.7 MHz min 1170 MHz max 1965 MHz
Power: avg 891.0 W min 258.743 W max 1013.25 W
Temp: avg 46.6 C min 32 C max 49 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.133     1965     258.7       32          none   |================================|
      54.164     1965     258.7       32          none   |================================|
     105.183     1365     340.1       40          none   |======================          |
     155.829     1365     340.1       40          none   |======================          |
     206.774     1290     417.5       42    SwPowerCap   |=====================           |
     257.454     1290     417.5       42    SwPowerCap   |=====================           |
     308.376     1320     493.4       44    SwPowerCap   |=====================           |
     360.019     1320     493.4       44    SwPowerCap   |=====================           |
     416.121     1342     572.9       45    SwPowerCap   |======================          |
     466.908     1342     572.9       45    SwPowerCap   |======================          |
     517.887     1207     640.7       45    SwPowerCap   |====================            |
     568.680     1207     640.7       45    SwPowerCap   |====================            |
     619.627     1237     719.1       45    SwPowerCap   |====================            |
     670.420     1237     719.1       45    SwPowerCap   |====================            |
     721.428     1312     790.8       46    SwPowerCap   |=====================           |
     772.223     1312     790.8       46    SwPowerCap   |=====================           |
     823.246     1222     853.8       46    SwPowerCap   |====================            |
     874.065     1222     853.8       46    SwPowerCap   |====================            |
     924.952     1380     941.2       47    SwPowerCap   |======================          |
     975.750     1380     941.2       47    SwPowerCap   |======================          |
    1026.655     1170    1013.2       46    SwPowerCap   |===================             |
    1077.473     1170    1013.2       46    SwPowerCap   |===================             |
    1128.413     1305    1003.5       47    SwPowerCap   |=====================           |
    1179.313     1305    1003.5       47    SwPowerCap   |=====================           |
    1230.257     1230    1002.3       47    SwPowerCap   |====================            |
    1281.161     1230    1002.3       47    SwPowerCap   |====================            |
    1332.117     1395     994.9       47    SwPowerCap   |=======================         |
    1383.069     1395     994.9       47    SwPowerCap   |=======================         |
    1433.923     1305     995.1       47    SwPowerCap   |=====================           |
    1484.741     1305     995.1       47    SwPowerCap   |=====================           |
    1535.634     1237     989.3       47    SwPowerCap   |====================            |
    1586.456     1237     989.3       47    SwPowerCap   |====================            |
    1637.302     1282     992.6       47    SwPowerCap   |=====================           |
    1688.109     1282     992.6       47    SwPowerCap   |=====================           |
    1739.053     1342     993.6       47    SwPowerCap   |======================          |
    1789.960     1342     993.6       47    SwPowerCap   |======================          |
    1840.927     1357     989.4       47    SwPowerCap   |======================          |
    1891.789     1357     989.4       47    SwPowerCap   |======================          |
    1942.574     1267     989.2       48    SwPowerCap   |=====================           |
    1993.489     1267     989.2       48    SwPowerCap   |=====================           |
    2044.306     1342     988.7       48    SwPowerCap   |======================          |
    2095.260     1342     988.7       48    SwPowerCap   |======================          |
    2146.071     1305     991.0       48    SwPowerCap   |=====================           |
    2196.930     1305     991.0       48    SwPowerCap   |=====================           |
    2247.734     1335     991.2       48    SwPowerCap   |======================          |
    2299.571     1335     991.2       48    SwPowerCap   |======================          |
    2350.409     1320     996.0       48    SwPowerCap   |=====================           |
    2401.298     1320     996.0       48    SwPowerCap   |=====================           |
    2452.154     1282     989.7       48    SwPowerCap   |=====================           |
    2502.973     1305     989.7       48    SwPowerCap   |=====================           |
    2553.860     1305     987.5       48    SwPowerCap   |=====================           |
    2604.536     1327     987.5       48    SwPowerCap   |======================          |
    2655.428     1327     986.3       48    SwPowerCap   |======================          |
    2706.282     1282     988.0       48    SwPowerCap   |=====================           |
    2757.133     1282     988.0       48    SwPowerCap   |=====================           |
    2808.026     1372     994.5       49    SwPowerCap   |======================          |
    2858.950     1372     994.5       49    SwPowerCap   |======================          |
    2919.999     1245     992.8       48    SwPowerCap   |====================            |
    2970.746     1245     992.8       48    SwPowerCap   |====================            |
    3021.706     1282     991.7       48    SwPowerCap   |=====================           |
    3072.453     1282     991.7       48    SwPowerCap   |=====================           |
    3123.281     1312     987.9       48    SwPowerCap   |=====================           |
    3174.094     1312     987.9       48    SwPowerCap   |=====================           |
    3224.984     1260     988.4       48    SwPowerCap   |=====================           |
    3275.707     1260     988.4       48    SwPowerCap   |=====================           |
    3326.690     1237     988.3       48    SwPowerCap   |====================            |
    3380.398     1237     988.3       48    SwPowerCap   |====================            |
    3431.294     1290     988.3       49    SwPowerCap   |=====================           |
    3481.933     1290     988.3       49    SwPowerCap   |=====================           |
    3532.803     1245     989.6       48    SwPowerCap   |====================            |
    3583.416     1245     989.6       48    SwPowerCap   |====================            |
    3634.170     1245     990.5       49    SwPowerCap   |====================            |
    3684.779     1245     990.5       49    SwPowerCap   |====================            |
    3735.630     1252     991.5       48    SwPowerCap   |====================            |
    3786.277     1252     991.5       48    SwPowerCap   |====================            |
    3837.256     1372     984.3       48    SwPowerCap   |======================          |
    3887.897     1372     984.3       48    SwPowerCap   |======================          |
Average Runtime: 788.732 us
Average Throughput: 1394.02 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 3864.791 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3829 J (avg 990.7 W over window)
SM Clock: avg 1363.6 MHz sd 132.2 MHz min 1312 MHz max 1965 MHz
Power: avg 886.0 W min 258.665 W max 1006.97 W
Temp: avg 59.9 C min 45 C max 62 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.104     1965     258.7       45          none   |================================|
      50.847     1965     258.7       45          none   |================================|
     101.756     1875     308.5       45          none   |=============================== |
     152.592     1875     308.5       45          none   |=============================== |
     203.557     1350     376.7       55    SwPowerCap   |======================          |
     254.456     1350     376.7       55    SwPowerCap   |======================          |
     305.344     1365     469.9       56    SwPowerCap   |======================          |
     356.204     1365     469.9       56    SwPowerCap   |======================          |
     407.091     1365     543.6       58    SwPowerCap   |======================          |
     457.998     1365     543.6       58    SwPowerCap   |======================          |
     508.756     1365     619.9       59    SwPowerCap   |======================          |
     559.668     1312     682.5       59    SwPowerCap   |=====================           |
     610.444     1312     682.5       59    SwPowerCap   |=====================           |
     661.368     1327     763.0       59    SwPowerCap   |======================          |
     712.151     1327     763.0       59    SwPowerCap   |======================          |
     763.111     1312     835.9       60    SwPowerCap   |=====================           |
     813.880     1312     835.9       60    SwPowerCap   |=====================           |
     864.966     1335     909.9       60    SwPowerCap   |======================          |
     915.725     1335     909.9       60    SwPowerCap   |======================          |
     966.669     1335     982.6       60    SwPowerCap   |======================          |
    1017.520     1335     982.6       60    SwPowerCap   |======================          |
    1068.460     1342    1007.0       60    SwPowerCap   |======================          |
    1119.201     1342    1007.0       60    SwPowerCap   |======================          |
    1170.215     1342    1000.0       60    SwPowerCap   |======================          |
    1220.946     1342    1000.0       60    SwPowerCap   |======================          |
    1272.018     1312     996.7       61    SwPowerCap   |=====================           |
    1322.760     1312     996.7       61    SwPowerCap   |=====================           |
    1373.702     1335     992.0       61    SwPowerCap   |======================          |
    1424.439     1335     992.0       61    SwPowerCap   |======================          |
    1475.339     1312     987.6       61    SwPowerCap   |=====================           |
    1526.069     1312     987.6       61    SwPowerCap   |=====================           |
    1577.039     1335     990.1       61    SwPowerCap   |======================          |
    1627.789     1335     990.1       61    SwPowerCap   |======================          |
    1678.764     1312     990.7       61    SwPowerCap   |=====================           |
    1729.515     1312     990.7       61    SwPowerCap   |=====================           |
    1780.562     1327     990.6       61    SwPowerCap   |======================          |
    1831.327     1327     990.6       61    SwPowerCap   |======================          |
    1881.364     1335     989.7       61    SwPowerCap   |======================          |
    1932.146     1335     989.7       61    SwPowerCap   |======================          |
    1983.148     1335     988.5       61    SwPowerCap   |======================          |
    2034.067     1335     988.5       61    SwPowerCap   |======================          |
    2084.950     1327     987.6       61    SwPowerCap   |======================          |
    2135.705     1327     987.6       61    SwPowerCap   |======================          |
    2186.683     1342     988.0       61    SwPowerCap   |======================          |
    2237.458     1342     988.0       61    SwPowerCap   |======================          |
    2288.475     1342     988.7       62    SwPowerCap   |======================          |
    2339.203     1342     988.7       62    SwPowerCap   |======================          |
    2390.195     1335     988.8       61    SwPowerCap   |======================          |
    2440.947     1335     988.8       61    SwPowerCap   |======================          |
    2491.923     1335     988.7       62    SwPowerCap   |======================          |
    2542.672     1335     988.7       62    SwPowerCap   |======================          |
    2593.676     1335     988.1       62    SwPowerCap   |======================          |
    2644.443     1335     988.1       62    SwPowerCap   |======================          |
    2695.500     1335     987.3       62    SwPowerCap   |======================          |
    2746.259     1335     987.3       62    SwPowerCap   |======================          |
    2797.319     1335     988.5       62    SwPowerCap   |======================          |
    2848.079     1335     988.5       62    SwPowerCap   |======================          |
    2899.078     1335     988.7       62    SwPowerCap   |======================          |
    2949.821     1335     988.7       62    SwPowerCap   |======================          |
    3000.006     1335     989.4       62    SwPowerCap   |======================          |
    3050.784     1335     989.4       62    SwPowerCap   |======================          |
    3101.704     1312     989.8       62    SwPowerCap   |=====================           |
    3152.442     1312     989.8       62    SwPowerCap   |=====================           |
    3203.455     1312     989.3       62    SwPowerCap   |=====================           |
    3254.203     1312     989.3       62    SwPowerCap   |=====================           |
    3305.292     1312     987.5       62    SwPowerCap   |=====================           |
    3356.103     1312     987.5       62    SwPowerCap   |=====================           |
    3407.097     1335     987.6       62    SwPowerCap   |======================          |
    3457.828     1335     987.6       62    SwPowerCap   |======================          |
    3508.627     1335     987.5       62    SwPowerCap   |======================          |
    3559.474     1342     987.5       62    SwPowerCap   |======================          |
    3610.366     1342     987.8       62    SwPowerCap   |======================          |
    3661.279     1335     987.7       62    SwPowerCap   |======================          |
    3712.199     1335     987.7       62    SwPowerCap   |======================          |
    3763.076     1335     987.6       62    SwPowerCap   |======================          |
    3813.943     1335     987.6       62    SwPowerCap   |======================          |
Average Runtime: 772.354 us
Average Throughput: 1423.59 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 3816.223 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3740 J (avg 980.1 W over window)
SM Clock: avg 1343.1 MHz sd 130.9 MHz min 1260 MHz max 1965 MHz
Power: avg 882.9 W min 258.515 W max 1015.9 W
Temp: avg 51.5 C min 37 C max 54 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.072     1965     258.5       37          none   |================================|
      51.382     1965     275.9       37          none   |================================|
     102.087     1965     275.9       37          none   |================================|
     153.160     1395     360.3       46    SwPowerCap   |=======================         |
     204.057     1395     360.3       46    SwPowerCap   |=======================         |
     255.053     1395     439.1       48    SwPowerCap   |=======================         |
     305.897     1395     439.1       48    SwPowerCap   |=======================         |
     356.902     1372     511.8       49    SwPowerCap   |======================          |
     407.749     1372     511.8       49    SwPowerCap   |======================          |
     458.816     1395     593.7       50    SwPowerCap   |=======================         |
     509.550     1395     593.7       50    SwPowerCap   |=======================         |
     560.576     1410     669.9       51    SwPowerCap   |=======================         |
     611.442     1410     669.9       51    SwPowerCap   |=======================         |
     662.419     1260     731.1       51    SwPowerCap   |=====================           |
     713.285     1260     731.1       51    SwPowerCap   |=====================           |
     763.335     1275     802.1       51    SwPowerCap   |=====================           |
     814.172     1275     802.1       51    SwPowerCap   |=====================           |
     865.230     1305     884.6       51    SwPowerCap   |=====================           |
     916.071     1305     884.6       51    SwPowerCap   |=====================           |
     967.107     1312     957.7       52    SwPowerCap   |=====================           |
    1017.943     1312     957.7       52    SwPowerCap   |=====================           |
    1068.936     1305    1015.9       52    SwPowerCap   |=====================           |
    1119.741     1305    1015.9       52    SwPowerCap   |=====================           |
    1170.805     1320    1002.7       52    SwPowerCap   |=====================           |
    1221.592     1320    1002.7       52    SwPowerCap   |=====================           |
    1272.632     1305     999.7       52    SwPowerCap   |=====================           |
    1323.458     1305     999.7       52    SwPowerCap   |=====================           |
    1374.496     1305     994.4       52    SwPowerCap   |=====================           |
    1425.278     1305     994.4       52    SwPowerCap   |=====================           |
    1476.303     1305     989.6       52    SwPowerCap   |=====================           |
    1527.072     1312     989.6       52    SwPowerCap   |=====================           |
    1578.085     1312     984.9       52    SwPowerCap   |=====================           |
    1628.853     1305     988.0       52    SwPowerCap   |=====================           |
    1679.827     1305     988.0       52    SwPowerCap   |=====================           |
    1730.628     1305     989.4       53    SwPowerCap   |=====================           |
    1781.656     1305     989.4       53    SwPowerCap   |=====================           |
    1832.493     1305     989.8       53    SwPowerCap   |=====================           |
    1883.471     1305     989.8       53    SwPowerCap   |=====================           |
    1934.281     1305     989.5       53    SwPowerCap   |=====================           |
    1985.107     1305     989.5       53    SwPowerCap   |=====================           |
    2035.867     1320     990.3       53    SwPowerCap   |=====================           |
    2086.842     1320     990.3       53    SwPowerCap   |=====================           |
    2137.677     1305     989.9       53    SwPowerCap   |=====================           |
    2187.917     1305     989.9       53    SwPowerCap   |=====================           |
    2238.726     1305     987.6       53    SwPowerCap   |=====================           |
    2289.797     1305     987.6       53    SwPowerCap   |=====================           |
    2340.571     1312     989.1       53    SwPowerCap   |=====================           |
    2391.522     1312     989.1       53    SwPowerCap   |=====================           |
    2442.181     1305     988.9       53    SwPowerCap   |=====================           |
    2492.990     1305     988.9       53    SwPowerCap   |=====================           |
    2543.682     1305     989.2       53    SwPowerCap   |=====================           |
    2594.503     1305     989.2       53    SwPowerCap   |=====================           |
    2645.186     1305     987.7       53    SwPowerCap   |=====================           |
    2696.076     1305     987.7       53    SwPowerCap   |=====================           |
    2746.921     1305     987.5       53    SwPowerCap   |=====================           |
    2797.862     1305     987.5       53    SwPowerCap   |=====================           |
    2848.802     1305     987.3       53    SwPowerCap   |=====================           |
    2899.721     1305     987.3       53    SwPowerCap   |=====================           |
    2950.714     1305     988.1       53    SwPowerCap   |=====================           |
    3001.532     1305     988.1       53    SwPowerCap   |=====================           |
    3052.484     1305     987.0       53    SwPowerCap   |=====================           |
    3103.407     1305     987.0       53    SwPowerCap   |=====================           |
    3154.424     1305     986.6       53    SwPowerCap   |=====================           |
    3205.344     1305     986.6       53    SwPowerCap   |=====================           |
    3256.354     1320     989.6       54    SwPowerCap   |=====================           |
    3307.348     1320     989.6       54    SwPowerCap   |=====================           |
    3358.343     1305     988.8       53    SwPowerCap   |=====================           |
    3409.246     1305     988.8       53    SwPowerCap   |=====================           |
    3460.109     1312     989.7       53    SwPowerCap   |=====================           |
    3510.935     1312     989.7       53    SwPowerCap   |=====================           |
    3561.819     1305     990.6       54    SwPowerCap   |=====================           |
    3612.793     1305     990.6       54    SwPowerCap   |=====================           |
    3663.614     1305     990.5       54    SwPowerCap   |=====================           |
    3714.494     1305     990.5       54    SwPowerCap   |=====================           |
    3765.352     1305     990.2       54    SwPowerCap   |=====================           |
Average Runtime: 764.052 us
Average Throughput: 1439.05 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3859.823 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3837 J (avg 994.1 W over window)
SM Clock: avg 1283.5 MHz sd 143.4 MHz min 1222 MHz max 1965 MHz
Power: avg 885.0 W min 254.727 W max 1025.43 W
Temp: avg 51.5 C min 37 C max 53 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.215     1965     254.7       37          none   |================================|
      51.985     1965     266.1       43          none   |================================|
     103.087     1965     266.1       43          none   |================================|
     154.128     1372     360.8       46          none   |======================          |
     204.462     1372     360.8       46          none   |======================          |
     255.385     1305     437.2       48    SwPowerCap   |=====================           |
     305.677     1305     437.2       48    SwPowerCap   |=====================           |
     356.462     1342     515.7       49    SwPowerCap   |======================          |
     407.430     1342     515.7       49    SwPowerCap   |======================          |
     458.358     1305     593.2       50    SwPowerCap   |=====================           |
     508.504     1305     593.2       50    SwPowerCap   |=====================           |
     559.209     1342     669.9       50    SwPowerCap   |======================          |
     610.321     1342     669.9       50    SwPowerCap   |======================          |
     661.018     1230     739.9       50    SwPowerCap   |====================            |
     711.340     1230     739.9       50    SwPowerCap   |====================            |
     762.243     1237     815.2       51    SwPowerCap   |====================            |
     812.599     1237     815.2       51    SwPowerCap   |====================            |
     863.361     1252     887.2       51    SwPowerCap   |====================            |
     914.021     1252     887.2       51    SwPowerCap   |====================            |
     964.450     1267     961.3       52    SwPowerCap   |=====================           |
    1014.821     1260     961.3       52    SwPowerCap   |=====================           |
    1065.403     1260    1025.4       52    SwPowerCap   |=====================           |
    1115.700     1275    1025.4       52    SwPowerCap   |=====================           |
    1168.687     1275    1006.9       52    SwPowerCap   |=====================           |
    1219.237     1237    1001.7       52    SwPowerCap   |====================            |
    1269.472     1237    1001.7       52    SwPowerCap   |====================            |
    1319.964     1245     996.9       52    SwPowerCap   |====================            |
    1370.409     1245     996.9       52    SwPowerCap   |====================            |
    1420.798     1252     994.4       52    SwPowerCap   |====================            |
    1472.438     1252     994.4       52    SwPowerCap   |====================            |
    1524.349     1237     989.2       52    SwPowerCap   |====================            |
    1574.813     1237     989.2       52    SwPowerCap   |====================            |
    1625.460     1237     991.6       52    SwPowerCap   |====================            |
    1675.610     1237     991.6       52    SwPowerCap   |====================            |
    1726.732     1222     992.9       52    SwPowerCap   |====================            |
    1777.098     1222     992.9       52    SwPowerCap   |====================            |
    1827.670     1252     993.6       53    SwPowerCap   |====================            |
    1901.071     1252     993.6       53    SwPowerCap   |====================            |
    1953.476     1275     993.5       53    SwPowerCap   |=====================           |
    2004.633     1275     993.5       53    SwPowerCap   |=====================           |
    2055.713     1275     991.6       53    SwPowerCap   |=====================           |
    2106.944     1275     991.6       53    SwPowerCap   |=====================           |
    2158.026     1245     992.7       53    SwPowerCap   |====================            |
    2208.369     1245     992.7       53    SwPowerCap   |====================            |
    2258.753     1237     991.7       53    SwPowerCap   |====================            |
    2309.084     1237     991.7       53    SwPowerCap   |====================            |
    2359.370     1222     993.0       53    SwPowerCap   |====================            |
    2410.032     1222     993.0       53    SwPowerCap   |====================            |
    2460.786     1237     992.4       53    SwPowerCap   |====================            |
    2511.824     1237     992.4       53    SwPowerCap   |====================            |
    2562.385     1230     992.4       53    SwPowerCap   |====================            |
    2612.729     1230     992.4       53    SwPowerCap   |====================            |
    2662.992     1260     992.0       53    SwPowerCap   |=====================           |
    2714.172     1260     992.0       53    SwPowerCap   |=====================           |
    2766.618     1237     990.7       53    SwPowerCap   |====================            |
    2849.125     1237     990.7       53    SwPowerCap   |====================            |
    2899.732     1237     990.7       53    SwPowerCap   |====================            |
    2950.000     1237     990.1       53    SwPowerCap   |====================            |
    3000.390     1237     990.1       53    SwPowerCap   |====================            |
    3050.557     1230     989.9       53    SwPowerCap   |====================            |
    3101.347     1230     989.9       53    SwPowerCap   |====================            |
    3151.789     1237     989.0       53    SwPowerCap   |====================            |
    3201.909     1237     989.0       53    SwPowerCap   |====================            |
    3252.738     1237     989.4       53    SwPowerCap   |====================            |
    3303.150     1237     989.4       53    SwPowerCap   |====================            |
    3354.008     1237     988.5       53    SwPowerCap   |====================            |
    3404.420     1237     988.5       53    SwPowerCap   |====================            |
    3454.530     1237     988.6       53    SwPowerCap   |====================            |
    3504.905     1237     988.6       53    SwPowerCap   |====================            |
    3555.863     1222     988.0       53    SwPowerCap   |====================            |
    3606.620     1222     988.0       53    SwPowerCap   |====================            |
    3657.347     1237     988.0       53    SwPowerCap   |====================            |
    3707.609     1237     988.0       53    SwPowerCap   |====================            |
    3758.626     1237     987.8       53    SwPowerCap   |====================            |
    3809.081     1237     987.8       53    SwPowerCap   |====================            |
Average Runtime: 769.484 us
Average Throughput: 1428.89 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 4077.617 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4001 J (avg 981.4 W over window)
SM Clock: avg 1205.6 MHz sd 151.7 MHz min 1132 MHz max 1965 MHz
Power: avg 889.8 W min 250.867 W max 1004.76 W
Temp: avg 44.3 C min 30 C max 47 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.103     1965     250.9       30          none   |================================|
      51.522     1965     250.9       30          none   |================================|
     102.344     1965     306.8       30          none   |================================|
     153.233     1132     306.8       30          none   |==================              |
     204.008     1132     383.7       39    SwPowerCap   |==================              |
     254.886     1260     383.7       39    SwPowerCap   |=====================           |
     305.666     1260     458.6       40    SwPowerCap   |=====================           |
     356.455     1222     538.7       40    SwPowerCap   |====================            |
     407.259     1222     538.7       42    SwPowerCap   |====================            |
     458.085     1230     603.3       43    SwPowerCap   |====================            |
     508.898     1230     603.3       43    SwPowerCap   |====================            |
     559.687     1170     676.2       43    SwPowerCap   |===================             |
     610.508     1170     676.2       43    SwPowerCap   |===================             |
     661.315     1170     748.6       43    SwPowerCap   |===================             |
     712.109     1170     748.6       43    SwPowerCap   |===================             |
     762.720     1155     832.8       44    SwPowerCap   |===================             |
     813.554     1155     832.8       44    SwPowerCap   |===================             |
     864.390     1162     891.2       44    SwPowerCap   |===================             |
     915.313     1162     891.2       44    SwPowerCap   |===================             |
     966.188     1170     978.7       45    SwPowerCap   |===================             |
    1017.019     1170     978.7       45    SwPowerCap   |===================             |
    1067.902     1155    1004.8       44    SwPowerCap   |===================             |
    1118.668     1155    1004.8       44    SwPowerCap   |===================             |
    1169.508     1162     994.0       44    SwPowerCap   |===================             |
    1225.388     1162     994.0       44    SwPowerCap   |===================             |
    1276.248     1147     991.1       45    SwPowerCap   |===================             |
    1327.088     1147     991.1       45    SwPowerCap   |===================             |
    1378.025     1177     985.4       45    SwPowerCap   |===================             |
    1428.944     1177     985.4       45    SwPowerCap   |===================             |
    1479.825     1170     980.2       45    SwPowerCap   |===================             |
    1530.673     1170     980.2       45    SwPowerCap   |===================             |
    1581.542     1162     984.1       45    SwPowerCap   |===================             |
    1632.356     1162     984.1       45    SwPowerCap   |===================             |
    1683.246     1155     988.1       46    SwPowerCap   |===================             |
    1734.164     1155     988.1       46    SwPowerCap   |===================             |
    1784.950     1170     986.2       45    SwPowerCap   |===================             |
    1835.879     1170     986.2       45    SwPowerCap   |===================             |
    1886.705     1170     989.1       46    SwPowerCap   |===================             |
    1937.652     1170     989.1       46    SwPowerCap   |===================             |
    1990.553     1140     987.4       46    SwPowerCap   |===================             |
    2041.380     1140     987.4       46    SwPowerCap   |===================             |
    2092.256     1192     987.2       45    SwPowerCap   |===================             |
    2143.016     1192     987.2       45    SwPowerCap   |===================             |
    2193.844     1170     987.5       46    SwPowerCap   |===================             |
    2244.595     1170     987.5       46    SwPowerCap   |===================             |
    2295.445     1192     987.5       46    SwPowerCap   |===================             |
    2346.230     1192     987.5       46    SwPowerCap   |===================             |
    2397.104     1170     989.7       46    SwPowerCap   |===================             |
    2447.989     1170     989.7       46    SwPowerCap   |===================             |
    2500.974     1170     989.7       46    SwPowerCap   |===================             |
    2551.728     1170     989.7       46    SwPowerCap   |===================             |
    2602.673     1170     990.2       46    SwPowerCap   |===================             |
    2653.428     1170     990.2       46    SwPowerCap   |===================             |
    2704.351     1170     984.8       46    SwPowerCap   |===================             |
    2755.043     1200     984.8       46    SwPowerCap   |====================            |
    2805.913     1200     986.3       46    SwPowerCap   |====================            |
    2856.591     1170     986.3       46    SwPowerCap   |===================             |
    2907.593     1170     987.6       46    SwPowerCap   |===================             |
    2958.357     1170     987.6       46    SwPowerCap   |===================             |
    3009.383     1170     987.6       46    SwPowerCap   |===================             |
    3060.086     1170     988.0       46    SwPowerCap   |===================             |
    3112.020     1170     988.0       46    SwPowerCap   |===================             |
    3162.723     1200     988.4       46    SwPowerCap   |====================            |
    3213.599     1200     988.4       46    SwPowerCap   |====================            |
    3264.306     1192     989.1       46    SwPowerCap   |===================             |
    3315.252     1192     989.1       46    SwPowerCap   |===================             |
    3365.929     1185     987.2       47    SwPowerCap   |===================             |
    3416.869     1185     987.2       47    SwPowerCap   |===================             |
    3467.630     1170     987.6       46    SwPowerCap   |===================             |
    3518.799     1170     987.6       46    SwPowerCap   |===================             |
    3569.524     1147     986.8       46    SwPowerCap   |===================             |
    3620.463     1147     986.8       46    SwPowerCap   |===================             |
    3671.182     1177     987.8       46    SwPowerCap   |===================             |
    3722.169     1177     987.8       46    SwPowerCap   |===================             |
    3772.927     1192     988.8       47    SwPowerCap   |===================             |
    3823.763     1192     988.8       47    SwPowerCap   |===================             |
    3874.473     1192     988.0       47    SwPowerCap   |===================             |
    3925.381     1192     988.0       47    SwPowerCap   |===================             |
    3976.118     1185     986.5       47    SwPowerCap   |===================             |
    4026.971     1185     986.5       47    SwPowerCap   |===================             |
Average Runtime: 815.82 us
Average Throughput: 1347.74 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3963.743 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3947 J (avg 995.8 W over window)
SM Clock: avg 1327.1 MHz sd 108.2 MHz min 1230 MHz max 1965 MHz
Power: avg 888.2 W min 253.807 W max 1009.77 W
Temp: avg 45.5 C min 32 C max 48 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.149     1965     253.8       32          none   |================================|
      51.863     1965     253.8       32          none   |================================|
     102.693     1432     318.4       32    SwPowerCap   |=======================         |
     153.643     1432     318.4       32    SwPowerCap   |=======================         |
     204.501     1350     401.9       41    SwPowerCap   |======================          |
     255.358     1350     401.9       41    SwPowerCap   |======================          |
     306.216     1350     477.2       42    SwPowerCap   |======================          |
     357.130     1350     477.2       42    SwPowerCap   |======================          |
     408.050     1357     556.9       44    SwPowerCap   |======================          |
     458.953     1357     556.9       44    SwPowerCap   |======================          |
     509.896     1350     633.4       44    SwPowerCap   |======================          |
     560.683     1350     633.4       44    SwPowerCap   |======================          |
     611.637     1230     703.8       45    SwPowerCap   |====================            |
     662.523     1230     703.8       45    SwPowerCap   |====================            |
     713.506     1297     777.7       44    SwPowerCap   |=====================           |
     764.355     1297     777.7       44    SwPowerCap   |=====================           |
     815.431     1282     847.9       45    SwPowerCap   |=====================           |
     866.334     1282     847.9       45    SwPowerCap   |=====================           |
     917.225     1305     923.7       45    SwPowerCap   |=====================           |
     968.174     1305     923.7       45    SwPowerCap   |=====================           |
    1019.097     1305     996.6       46    SwPowerCap   |=====================           |
    1070.051     1305     996.6       46    SwPowerCap   |=====================           |
    1120.915     1305    1009.8       46    SwPowerCap   |=====================           |
    1171.830     1305    1009.8       46    SwPowerCap   |=====================           |
    1222.637     1305    1000.4       46    SwPowerCap   |=====================           |
    1273.568     1305    1000.4       46    SwPowerCap   |=====================           |
    1324.422     1305     997.8       46    SwPowerCap   |=====================           |
    1375.305     1305     997.8       46    SwPowerCap   |=====================           |
    1426.183     1305     992.4       46    SwPowerCap   |=====================           |
    1477.017     1312     992.4       46    SwPowerCap   |=====================           |
    1528.988     1312     987.6       46    SwPowerCap   |=====================           |
    1579.744     1305     989.0       46    SwPowerCap   |=====================           |
    1630.608     1305     989.0       46    SwPowerCap   |=====================           |
    1681.396     1305     991.8       47    SwPowerCap   |=====================           |
    1732.219     1305     991.8       47    SwPowerCap   |=====================           |
    1783.023     1305     993.1       47    SwPowerCap   |=====================           |
    1834.014     1305     993.1       47    SwPowerCap   |=====================           |
    1884.874     1275     992.8       47    SwPowerCap   |=====================           |
    1935.721     1275     992.8       47    SwPowerCap   |=====================           |
    1986.565     1305     991.5       47    SwPowerCap   |=====================           |
    2037.380     1305     991.5       47    SwPowerCap   |=====================           |
    2088.240     1320     991.3       47    SwPowerCap   |=====================           |
    2139.045     1320     991.3       47    SwPowerCap   |=====================           |
    2189.896     1305     992.2       47    SwPowerCap   |=====================           |
    2240.599     1305     992.2       47    SwPowerCap   |=====================           |
    2291.531     1305     992.6       47    SwPowerCap   |=====================           |
    2345.383     1305     992.6       47    SwPowerCap   |=====================           |
    2426.765     1320     993.7       47    SwPowerCap   |=====================           |
    2477.630     1305     993.7       47    SwPowerCap   |=====================           |
    2528.517     1305     993.5       47    SwPowerCap   |=====================           |
    2579.343     1305     993.5       47    SwPowerCap   |=====================           |
    2630.220     1305     992.6       47    SwPowerCap   |=====================           |
    2681.054     1305     992.0       47    SwPowerCap   |=====================           |
    2738.960     1305     992.0       47    SwPowerCap   |=====================           |
    2789.805     1305     990.9       47    SwPowerCap   |=====================           |
    2840.754     1305     990.9       47    SwPowerCap   |=====================           |
    2891.621     1305     990.4       47    SwPowerCap   |=====================           |
    2942.465     1305     990.4       47    SwPowerCap   |=====================           |
    2993.322     1305     991.1       47    SwPowerCap   |=====================           |
    3044.156     1305     991.1       47    SwPowerCap   |=====================           |
    3094.949     1305     991.8       47    SwPowerCap   |=====================           |
    3145.712     1305     991.8       47    SwPowerCap   |=====================           |
    3196.443     1275     992.0       47    SwPowerCap   |=====================           |
    3247.164     1275     992.0       47    SwPowerCap   |=====================           |
    3301.213     1327     990.7       47    SwPowerCap   |======================          |
    3352.032     1327     990.7       47    SwPowerCap   |======================          |
    3403.124     1290     991.1       48    SwPowerCap   |=====================           |
    3453.970     1290     991.1       48    SwPowerCap   |=====================           |
    3504.931     1305     991.7       48    SwPowerCap   |=====================           |
    3555.820     1305     991.7       48    SwPowerCap   |=====================           |
    3606.741     1305     991.9       48    SwPowerCap   |=====================           |
    3657.475     1305     991.9       48    SwPowerCap   |=====================           |
    3708.492     1305     991.8       48    SwPowerCap   |=====================           |
    3759.220     1305     991.8       48    SwPowerCap   |=====================           |
    3810.329     1312     992.2       48    SwPowerCap   |=====================           |
    3861.092     1312     992.2       48    SwPowerCap   |=====================           |
    3913.160     1305     992.4       48    SwPowerCap   |=====================           |
Average Runtime: 790.39 us
Average Throughput: 1391.1 TFLOP/s
```

</details>

### 16384x16384x16384

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 16384 * 16384
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 5312.828 ms (104 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5248 J (avg 987.8 W over window)
SM Clock: avg 1283.8 MHz sd 118.3 MHz min 1200 MHz max 1965 MHz
Power: avg 916.3 W min 244.066 W max 1014.58 W
Temp: avg 46.1 C min 33 C max 48 C
Throttle: SwPowerCap

Trace (104 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.096     1965     244.1       33          none   |================================|
      51.064     1965     271.5       33          none   |================================|
     101.915     1965     271.5       33          none   |================================|
     152.810     1297     361.6       42          none   |=====================           |
     203.652     1297     361.6       42          none   |=====================           |
     254.472     1275     439.5       42    SwPowerCap   |=====================           |
     305.336     1275     439.5       42    SwPowerCap   |=====================           |
     356.057     1282     519.1       44    SwPowerCap   |=====================           |
     407.020     1282     519.1       44    SwPowerCap   |=====================           |
     457.906     1297     599.9       44    SwPowerCap   |=====================           |
     508.751     1297     599.9       44    SwPowerCap   |=====================           |
     559.676     1200     660.0       44    SwPowerCap   |====================            |
     610.601     1200     660.0       44    SwPowerCap   |====================            |
     661.378     1245     731.3       45    SwPowerCap   |====================            |
     712.278     1245     731.3       45    SwPowerCap   |====================            |
     763.096     1245     816.1       45    SwPowerCap   |====================            |
     813.875     1245     816.1       45    SwPowerCap   |====================            |
     865.821     1282     877.0       45    SwPowerCap   |=====================           |
     917.636     1282     877.0       45    SwPowerCap   |=====================           |
     968.563     1275     966.2       46    SwPowerCap   |=====================           |
    1019.342     1275     966.2       46    SwPowerCap   |=====================           |
    1070.216     1275    1014.6       46    SwPowerCap   |=====================           |
    1121.096     1275    1014.6       46    SwPowerCap   |=====================           |
    1172.028     1275     999.8       46    SwPowerCap   |=====================           |
    1222.944     1275     999.8       46    SwPowerCap   |=====================           |
    1273.740     1260     998.8       46    SwPowerCap   |=====================           |
    1330.650     1260     998.8       46    SwPowerCap   |=====================           |
    1381.205     1267     992.9       46    SwPowerCap   |=====================           |
    1431.945     1267     992.9       46    SwPowerCap   |=====================           |
    1482.631     1260     989.0       46    SwPowerCap   |=====================           |
    1533.396     1260     989.0       46    SwPowerCap   |=====================           |
    1584.094     1275     992.7       46    SwPowerCap   |=====================           |
    1636.018     1275     992.7       46    SwPowerCap   |=====================           |
    1687.904     1267     993.4       46    SwPowerCap   |=====================           |
    1740.776     1267     994.1       46    SwPowerCap   |=====================           |
    1791.592     1267     994.1       47    SwPowerCap   |=====================           |
    1842.384     1275     996.2       47    SwPowerCap   |=====================           |
    1893.147     1275     996.2       47    SwPowerCap   |=====================           |
    1949.010     1260     995.4       46    SwPowerCap   |=====================           |
    1999.552     1260     995.4       46    SwPowerCap   |=====================           |
    2050.355     1260     994.7       47    SwPowerCap   |=====================           |
    2100.929     1260     994.7       47    SwPowerCap   |=====================           |
    2151.790     1260     994.4       47    SwPowerCap   |=====================           |
    2202.460     1260     994.4       47    SwPowerCap   |=====================           |
    2253.286     1275     993.8       47    SwPowerCap   |=====================           |
    2303.956     1275     993.8       47    SwPowerCap   |=====================           |
    2354.651     1267     994.5       47    SwPowerCap   |=====================           |
    2405.311     1267     994.5       47    SwPowerCap   |=====================           |
    2456.203     1260     995.5       47    SwPowerCap   |=====================           |
    2506.853     1260     995.5       47    SwPowerCap   |=====================           |
    2557.813     1260     994.8       47    SwPowerCap   |=====================           |
    2608.509     1260     994.8       47    SwPowerCap   |=====================           |
    2659.383     1267     995.5       47    SwPowerCap   |=====================           |
    2710.025     1267     995.5       47    SwPowerCap   |=====================           |
    2760.464     1267     995.2       47    SwPowerCap   |=====================           |
    2811.163     1267     995.2       47    SwPowerCap   |=====================           |
    2863.837     1267     994.6       47    SwPowerCap   |=====================           |
    2914.584     1267     994.6       47    SwPowerCap   |=====================           |
    2965.325     1267     992.9       47    SwPowerCap   |=====================           |
    3016.154     1267     992.9       47    SwPowerCap   |=====================           |
    3068.980     1260     993.0       47    SwPowerCap   |=====================           |
    3119.863     1260     993.0       47    SwPowerCap   |=====================           |
    3170.557     1260     993.3       47    SwPowerCap   |=====================           |
    3221.355     1260     993.3       47    SwPowerCap   |=====================           |
    3272.068     1267     993.5       47    SwPowerCap   |=====================           |
    3329.215     1267     993.5       47    SwPowerCap   |=====================           |
    3380.030     1267     993.3       47    SwPowerCap   |=====================           |
    3431.207     1267     993.3       47    SwPowerCap   |=====================           |
    3481.995     1267     993.5       47    SwPowerCap   |=====================           |
    3532.856     1267     993.5       47    SwPowerCap   |=====================           |
    3584.767     1267     993.8       47    SwPowerCap   |=====================           |
    3635.617     1267     993.8       47    SwPowerCap   |=====================           |
    3686.462     1267     994.4       47    SwPowerCap   |=====================           |
    3738.143     1267     994.4       47    SwPowerCap   |=====================           |
    3789.029     1260     994.6       47    SwPowerCap   |=====================           |
    3839.252     1260     994.6       47    SwPowerCap   |=====================           |
    3890.395     1260     994.9       47    SwPowerCap   |=====================           |
    3941.269     1245     994.9       47    SwPowerCap   |====================            |
    3992.078     1245     995.1       47    SwPowerCap   |====================            |
    4042.920     1267     994.2       47    SwPowerCap   |=====================           |
    4093.730     1267     994.2       47    SwPowerCap   |=====================           |
    4144.485     1267     994.0       47    SwPowerCap   |=====================           |
    4195.211     1267     994.0       47    SwPowerCap   |=====================           |
    4245.981     1267     994.7       47    SwPowerCap   |=====================           |
    4296.710     1267     994.7       47    SwPowerCap   |=====================           |
    4347.501     1275     994.5       47    SwPowerCap   |=====================           |
    4398.435     1275     994.5       47    SwPowerCap   |=====================           |
    4449.541     1260     994.6       47    SwPowerCap   |=====================           |
    4500.090     1260     994.6       47    SwPowerCap   |=====================           |
    4550.844     1260     993.9       48    SwPowerCap   |=====================           |
    4601.861     1260     993.9       48    SwPowerCap   |=====================           |
    4652.657     1245     994.4       48    SwPowerCap   |====================            |
    4703.437     1245     994.4       48    SwPowerCap   |====================            |
    4754.289     1260     993.0       47    SwPowerCap   |=====================           |
    4805.093     1260     993.0       47    SwPowerCap   |=====================           |
    4855.857     1245     993.4       48    SwPowerCap   |====================            |
    4906.604     1245     993.4       48    SwPowerCap   |====================            |
    4957.413     1260     993.5       48    SwPowerCap   |=====================           |
    5008.090     1260     993.5       48    SwPowerCap   |=====================           |
    5058.884     1245     994.6       48    SwPowerCap   |====================            |
    5109.579     1245     994.6       48    SwPowerCap   |====================            |
    5160.437     1245     993.7       48    SwPowerCap   |====================            |
    5211.151     1245     993.7       48    SwPowerCap   |====================            |
    5261.938     1252     993.8       48    SwPowerCap   |====================            |
Average Runtime: 6393.93 us
Average Throughput: 1375.7 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 76 / 72, task rows: 33 / 31
Allocated device memory
Initialized device memory
Window: 5545.836 ms (109 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5499 J (avg 991.6 W over window)
SM Clock: avg 1149.8 MHz sd 149.4 MHz min 1087 MHz max 1965 MHz
Power: avg 922.9 W min 252.352 W max 1011.39 W
Temp: avg 49.2 C min 35 C max 52 C
Throttle: SwPowerCap

Trace (109 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.126     1965     252.4       35          none   |================================|
      52.020     1965     252.4       35          none   |================================|
     102.753     1852     318.4       35          none   |==============================  |
     153.609     1852     318.4       35          none   |==============================  |
     204.311     1140     397.8       43    SwPowerCap   |===================             |
     255.199     1140     397.8       43    SwPowerCap   |===================             |
     305.916     1185     475.7       45    SwPowerCap   |===================             |
     356.872     1185     475.7       45    SwPowerCap   |===================             |
     407.615     1162     555.7       46    SwPowerCap   |===================             |
     458.718     1162     555.7       46    SwPowerCap   |===================             |
     509.447     1170     631.4       47    SwPowerCap   |===================             |
     560.382     1170     631.4       47    SwPowerCap   |===================             |
     611.172     1125     703.1       46    SwPowerCap   |==================              |
     662.071     1125     703.1       46    SwPowerCap   |==================              |
     712.806     1110     776.0       48    SwPowerCap   |==================              |
     763.687     1110     776.0       48    SwPowerCap   |==================              |
     814.429     1087     838.6       48    SwPowerCap   |==================              |
     865.302     1087     838.6       48    SwPowerCap   |==================              |
     916.127     1125     910.9       48    SwPowerCap   |==================              |
     967.183     1125     910.9       48    SwPowerCap   |==================              |
    1018.060     1117    1000.0       49    SwPowerCap   |==================              |
    1068.967     1117    1000.0       49    SwPowerCap   |==================              |
    1119.786     1117    1011.4       49    SwPowerCap   |==================              |
    1170.677     1147    1011.4       49    SwPowerCap   |===================             |
    1221.429     1147    1007.0       49    SwPowerCap   |===================             |
    1272.303     1102    1005.4       49    SwPowerCap   |==================              |
    1323.117     1102    1005.4       49    SwPowerCap   |==================              |
    1373.992     1102    1000.4       49    SwPowerCap   |==================              |
    1424.887     1102    1000.4       49    SwPowerCap   |==================              |
    1475.724     1110     998.4       49    SwPowerCap   |==================              |
    1526.630     1110     998.4       49    SwPowerCap   |==================              |
    1577.440     1117    1001.8       49    SwPowerCap   |==================              |
    1628.307     1117    1001.8       49    SwPowerCap   |==================              |
    1679.029     1125    1003.2       49    SwPowerCap   |==================              |
    1729.814     1125    1003.2       49    SwPowerCap   |==================              |
    1780.612     1110    1003.1       50    SwPowerCap   |==================              |
    1831.459     1110    1003.1       50    SwPowerCap   |==================              |
    1882.315     1110    1003.4       50    SwPowerCap   |==================              |
    1933.251     1110    1003.4       50    SwPowerCap   |==================              |
    1984.111     1125    1002.6       50    SwPowerCap   |==================              |
    2034.982     1125    1002.6       50    SwPowerCap   |==================              |
    2085.850     1117    1003.5       50    SwPowerCap   |==================              |
    2136.642     1117    1003.5       50    SwPowerCap   |==================              |
    2187.443     1117    1002.5       50    SwPowerCap   |==================              |
    2238.233     1117    1002.5       50    SwPowerCap   |==================              |
    2288.994     1110     999.8       50    SwPowerCap   |==================              |
    2339.920     1110     999.8       50    SwPowerCap   |==================              |
    2390.588     1110     997.6       50    SwPowerCap   |==================              |
    2441.569     1110     997.6       50    SwPowerCap   |==================              |
    2492.253     1087     998.3       50    SwPowerCap   |==================              |
    2543.235     1087     998.3       50    SwPowerCap   |==================              |
    2593.964     1110     998.7       50    SwPowerCap   |==================              |
    2644.814     1110     998.7       50    SwPowerCap   |==================              |
    2695.480     1117     998.0       50    SwPowerCap   |==================              |
    2746.364     1117     998.0       50    SwPowerCap   |==================              |
    2797.087     1117     998.1       50    SwPowerCap   |==================              |
    2848.080     1117     998.1       50    SwPowerCap   |==================              |
    2898.778     1117     997.9       50    SwPowerCap   |==================              |
    2949.683     1117     997.9       50    SwPowerCap   |==================              |
    3000.499     1117     997.9       51    SwPowerCap   |==================              |
    3051.496     1117     997.9       51    SwPowerCap   |==================              |
    3102.255     1140     997.2       50    SwPowerCap   |===================             |
    3153.246     1140     997.2       50    SwPowerCap   |===================             |
    3203.987     1117     996.8       50    SwPowerCap   |==================              |
    3254.882     1117     996.8       50    SwPowerCap   |==================              |
    3305.609     1132     998.5       51    SwPowerCap   |==================              |
    3356.544     1132     998.5       51    SwPowerCap   |==================              |
    3407.243     1132    1000.6       51    SwPowerCap   |==================              |
    3458.252     1132    1000.6       51    SwPowerCap   |==================              |
    3508.976     1117     999.5       51    SwPowerCap   |==================              |
    3559.985     1117     999.5       51    SwPowerCap   |==================              |
    3610.674     1110     998.7       51    SwPowerCap   |==================              |
    3661.570     1110     998.7       51    SwPowerCap   |==================              |
    3712.308     1117     999.0       51    SwPowerCap   |==================              |
    3763.198     1117     999.0       51    SwPowerCap   |==================              |
    3813.915     1110     997.9       51    SwPowerCap   |==================              |
    3864.938     1110     997.9       51    SwPowerCap   |==================              |
    3915.673     1132     996.9       51    SwPowerCap   |==================              |
    3966.803     1132     996.9       51    SwPowerCap   |==================              |
    4017.568     1110     996.2       51    SwPowerCap   |==================              |
    4069.694     1110     996.2       51    SwPowerCap   |==================              |
    4120.428     1117     995.6       51    SwPowerCap   |==================              |
    4171.369     1117     995.6       51    SwPowerCap   |==================              |
    4222.103     1117     995.0       51    SwPowerCap   |==================              |
    4272.980     1117     995.0       51    SwPowerCap   |==================              |
    4323.742     1117     993.6       51    SwPowerCap   |==================              |
    4374.703     1110     992.3       51    SwPowerCap   |==================              |
    4425.442     1110     992.3       51    SwPowerCap   |==================              |
    4476.498     1117     993.0       51    SwPowerCap   |==================              |
    4527.217     1117     993.0       51    SwPowerCap   |==================              |
    4578.087     1117     993.3       51    SwPowerCap   |==================              |
    4628.372     1117     993.3       51    SwPowerCap   |==================              |
    4679.377     1117     994.1       51    SwPowerCap   |==================              |
    4730.126     1117     994.1       51    SwPowerCap   |==================              |
    4781.234     1117     994.3       51    SwPowerCap   |==================              |
    4832.009     1117     994.3       51    SwPowerCap   |==================              |
    4883.049     1110     994.7       51    SwPowerCap   |==================              |
    4933.800     1110     994.7       51    SwPowerCap   |==================              |
    4983.994     1125     995.4       51    SwPowerCap   |==================              |
    5034.788     1125     995.4       51    SwPowerCap   |==================              |
    5085.541     1132     996.1       51    SwPowerCap   |==================              |
    5136.394     1132     996.1       51    SwPowerCap   |==================              |
    5186.691     1117     997.0       51    SwPowerCap   |==================              |
    5237.460     1117     997.0       51    SwPowerCap   |==================              |
    5288.398     1132     997.1       51    SwPowerCap   |==================              |
    5339.127     1132     997.1       51    SwPowerCap   |==================              |
    5393.094     1132     998.1       51    SwPowerCap   |==================              |
    5443.942     1132     998.1       51    SwPowerCap   |==================              |
    5494.957     1125     998.3       52    SwPowerCap   |==================              |
Average Runtime: 6662.35 us
Average Throughput: 1320.27 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 5346.988 ms (105 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5331 J (avg 997.2 W over window)
SM Clock: avg 1287.9 MHz sd 119.1 MHz min 1177 MHz max 1965 MHz
Power: avg 914.2 W min 268.293 W max 1010.53 W
Temp: avg 46.7 C min 33 C max 48 C
Throttle: SwPowerCap

Trace (105 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.137     1965     271.5       33          none   |================================|
      51.500     1965     268.3       33          none   |================================|
     102.345     1965     268.3       33          none   |================================|
     153.381     1335     356.8       42    SwPowerCap   |======================          |
     204.226     1335     356.8       42    SwPowerCap   |======================          |
     256.101     1282     427.1       43    SwPowerCap   |=====================           |
     307.986     1282     427.1       43    SwPowerCap   |=====================           |
     358.879     1312     508.3       44    SwPowerCap   |=====================           |
     409.728     1312     508.3       44    SwPowerCap   |=====================           |
     460.592     1320     587.8       45    SwPowerCap   |=====================           |
     511.460     1320     587.8       45    SwPowerCap   |=====================           |
     562.343     1177     659.9       45    SwPowerCap   |===================             |
     613.169     1177     659.9       45    SwPowerCap   |===================             |
     664.025     1275     721.5       45    SwPowerCap   |=====================           |
     714.826     1275     721.5       45    SwPowerCap   |=====================           |
     765.710     1245     804.1       45    SwPowerCap   |====================            |
     816.591     1245     804.1       45    SwPowerCap   |====================            |
     867.502     1267     878.2       46    SwPowerCap   |=====================           |
     918.432     1267     878.2       46    SwPowerCap   |=====================           |
     969.305     1275     952.6       46    SwPowerCap   |=====================           |
    1020.229     1275     952.6       46    SwPowerCap   |=====================           |
    1071.085     1290    1010.5       46    SwPowerCap   |=====================           |
    1122.169     1290    1010.5       46    SwPowerCap   |=====================           |
    1173.017     1290    1003.6       47    SwPowerCap   |=====================           |
    1223.974     1290    1003.6       47    SwPowerCap   |=====================           |
    1274.905     1290    1000.8       47    SwPowerCap   |=====================           |
    1325.787     1260     997.4       47    SwPowerCap   |=====================           |
    1376.656     1260     997.4       47    SwPowerCap   |=====================           |
    1427.570     1290     993.4       47    SwPowerCap   |=====================           |
    1478.507     1290     993.4       47    SwPowerCap   |=====================           |
    1529.355     1260     994.8       47    SwPowerCap   |=====================           |
    1580.320     1260     994.8       47    SwPowerCap   |=====================           |
    1631.172     1260     996.0       47    SwPowerCap   |=====================           |
    1682.103     1260     996.0       47    SwPowerCap   |=====================           |
    1732.925     1275     996.2       47    SwPowerCap   |=====================           |
    1783.853     1275     996.2       47    SwPowerCap   |=====================           |
    1834.674     1282     996.5       47    SwPowerCap   |=====================           |
    1885.491     1282     996.5       47    SwPowerCap   |=====================           |
    1936.377     1290     994.7       47    SwPowerCap   |=====================           |
    1987.146     1290     994.7       47    SwPowerCap   |=====================           |
    2038.035     1245     995.3       47    SwPowerCap   |====================            |
    2088.817     1245     995.3       47    SwPowerCap   |====================            |
    2139.835     1245     994.3       47    SwPowerCap   |====================            |
    2190.725     1245     994.3       47    SwPowerCap   |====================            |
    2241.559     1305     996.0       48    SwPowerCap   |=====================           |
    2292.461     1305     996.0       48    SwPowerCap   |=====================           |
    2343.363     1267     994.1       47    SwPowerCap   |=====================           |
    2394.241     1267     994.1       47    SwPowerCap   |=====================           |
    2445.161     1237     991.3       47    SwPowerCap   |====================            |
    2496.053     1237     991.3       47    SwPowerCap   |====================            |
    2546.940     1245     990.4       48    SwPowerCap   |====================            |
    2597.822     1245     990.4       48    SwPowerCap   |====================            |
    2648.706     1290     989.8       47    SwPowerCap   |=====================           |
    2699.612     1290     989.8       47    SwPowerCap   |=====================           |
    2750.437     1245     989.8       48    SwPowerCap   |====================            |
    2801.381     1245     989.8       48    SwPowerCap   |====================            |
    2852.229     1237     990.9       48    SwPowerCap   |====================            |
    2903.096     1237     990.9       48    SwPowerCap   |====================            |
    2954.005     1305     991.9       48    SwPowerCap   |=====================           |
    3004.884     1305     991.9       48    SwPowerCap   |=====================           |
    3056.871     1260     989.5       48    SwPowerCap   |=====================           |
    3107.636     1260     989.5       48    SwPowerCap   |=====================           |
    3158.636     1237     991.1       48    SwPowerCap   |====================            |
    3209.328     1237     991.1       48    SwPowerCap   |====================            |
    3260.258     1245     990.0       48    SwPowerCap   |====================            |
    3310.935     1245     990.0       48    SwPowerCap   |====================            |
    3361.890     1245     990.4       48    SwPowerCap   |====================            |
    3412.610     1245     990.4       48    SwPowerCap   |====================            |
    3463.579     1245     990.7       48    SwPowerCap   |====================            |
    3514.276     1245     990.7       48    SwPowerCap   |====================            |
    3565.183     1245     990.8       48    SwPowerCap   |====================            |
    3615.892     1245     990.8       48    SwPowerCap   |====================            |
    3666.764     1275     992.5       48    SwPowerCap   |=====================           |
    3717.484     1275     992.5       48    SwPowerCap   |=====================           |
    3768.307     1245     992.7       48    SwPowerCap   |====================            |
    3818.946     1245     992.7       48    SwPowerCap   |====================            |
    3869.777     1290     990.3       48    SwPowerCap   |=====================           |
    3920.471     1290     990.3       48    SwPowerCap   |=====================           |
    3971.353     1290     990.0       48    SwPowerCap   |=====================           |
    4021.999     1290     990.0       48    SwPowerCap   |=====================           |
    4072.808     1260     990.9       48    SwPowerCap   |=====================           |
    4123.694     1260     990.9       48    SwPowerCap   |=====================           |
    4174.744     1260     987.5       48    SwPowerCap   |=====================           |
    4225.508     1275     987.5       48    SwPowerCap   |=====================           |
    4277.452     1275     988.1       48    SwPowerCap   |=====================           |
    4329.200     1245     989.2       48    SwPowerCap   |====================            |
    4380.106     1245     989.2       48    SwPowerCap   |====================            |
    4430.766     1260     991.2       48    SwPowerCap   |=====================           |
    4481.679     1260     991.2       48    SwPowerCap   |=====================           |
    4532.372     1290     990.7       48    SwPowerCap   |=====================           |
    4583.296     1290     990.7       48    SwPowerCap   |=====================           |
    4633.977     1290     990.5       48    SwPowerCap   |=====================           |
    4684.821     1290     990.5       48    SwPowerCap   |=====================           |
    4735.555     1275     989.0       48    SwPowerCap   |=====================           |
    4786.396     1275     989.0       48    SwPowerCap   |=====================           |
    4837.164     1245     992.0       48    SwPowerCap   |====================            |
    4888.024     1245     992.0       48    SwPowerCap   |====================            |
    4938.863     1290     991.0       48    SwPowerCap   |=====================           |
    4989.608     1290     991.0       48    SwPowerCap   |=====================           |
    5041.483     1260     990.4       48    SwPowerCap   |=====================           |
    5092.322     1260     990.4       48    SwPowerCap   |=====================           |
    5143.357     1275     991.4       48    SwPowerCap   |=====================           |
    5194.219     1275     991.4       48    SwPowerCap   |=====================           |
    5245.099     1245     990.4       48    SwPowerCap   |====================            |
    5296.005     1245     990.4       48    SwPowerCap   |====================            |
Average Runtime: 6444.56 us
Average Throughput: 1364.89 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 76 / 72, task rows: 33 / 31
Allocated device memory
Initialized device memory
Window: 5198.325 ms (101 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5186 J (avg 997.8 W over window)
SM Clock: avg 1316.0 MHz sd 115.4 MHz min 1192 MHz max 1965 MHz
Power: avg 916.9 W min 256.165 W max 1018.09 W
Temp: avg 55.5 C min 41 C max 58 C
Throttle: SwPowerCap

Trace (101 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.106     1965     256.4       41          none   |================================|
      51.273     1965     256.2       42          none   |================================|
     101.804     1965     256.2       42          none   |================================|
     152.887     1342     332.8       50    SwPowerCap   |======================          |
     203.393     1342     332.8       50    SwPowerCap   |======================          |
     254.510     1305     403.8       51    SwPowerCap   |=====================           |
     304.831     1335     403.8       51    SwPowerCap   |======================          |
     356.244     1335     496.7       52    SwPowerCap   |======================          |
     407.344     1342     576.2       52    SwPowerCap   |======================          |
     457.465     1342     576.2       53    SwPowerCap   |======================          |
     508.531     1320     653.4       54    SwPowerCap   |=====================           |
     559.533     1320     653.4       54    SwPowerCap   |=====================           |
     610.534     1192     722.8       53    SwPowerCap   |===================             |
     661.034     1192     722.8       53    SwPowerCap   |===================             |
     711.918     1297     794.2       54    SwPowerCap   |=====================           |
     762.541     1297     794.2       54    SwPowerCap   |=====================           |
     813.004     1290     857.6       55    SwPowerCap   |=====================           |
     863.613     1290     857.6       55    SwPowerCap   |=====================           |
     913.714     1297     927.6       55    SwPowerCap   |=====================           |
     964.698     1297     927.6       55    SwPowerCap   |=====================           |
    1015.297     1305    1018.1       55    SwPowerCap   |=====================           |
    1065.411     1305    1018.1       55    SwPowerCap   |=====================           |
    1116.274     1305    1008.8       56    SwPowerCap   |=====================           |
    1166.685     1305    1008.8       56    SwPowerCap   |=====================           |
    1217.771     1305    1005.1       56    SwPowerCap   |=====================           |
    1267.878     1305    1005.1       56    SwPowerCap   |=====================           |
    1318.190     1297    1000.3       56    SwPowerCap   |=====================           |
    1368.317     1297    1000.3       56    SwPowerCap   |=====================           |
    1419.095     1297     995.0       56    SwPowerCap   |=====================           |
    1469.714     1297     995.0       56    SwPowerCap   |=====================           |
    1520.105     1305     992.5       56    SwPowerCap   |=====================           |
    1570.349     1305     992.5       56    SwPowerCap   |=====================           |
    1620.828     1297     995.2       56    SwPowerCap   |=====================           |
    1671.258     1297     995.2       56    SwPowerCap   |=====================           |
    1721.721     1297     997.1       56    SwPowerCap   |=====================           |
    1771.917     1297     997.1       56    SwPowerCap   |=====================           |
    1822.825     1305     996.9       56    SwPowerCap   |=====================           |
    1873.452     1305     996.9       56    SwPowerCap   |=====================           |
    1924.562     1297     997.8       56    SwPowerCap   |=====================           |
    1974.831     1297     997.8       56    SwPowerCap   |=====================           |
    2025.450     1305     997.1       56    SwPowerCap   |=====================           |
    2076.207     1305     997.1       56    SwPowerCap   |=====================           |
    2127.194     1290     994.8       56    SwPowerCap   |=====================           |
    2177.909     1290     994.8       56    SwPowerCap   |=====================           |
    2228.852     1297     995.1       56    SwPowerCap   |=====================           |
    2279.172     1297     995.1       56    SwPowerCap   |=====================           |
    2329.820     1297     996.1       56    SwPowerCap   |=====================           |
    2380.765     1297     996.1       56    SwPowerCap   |=====================           |
    2431.140     1305     996.7       57    SwPowerCap   |=====================           |
    2481.343     1305     996.7       57    SwPowerCap   |=====================           |
    2532.183     1297     996.0       56    SwPowerCap   |=====================           |
    2583.387     1297     996.0       56    SwPowerCap   |=====================           |
    2634.669     1290     996.0       56    SwPowerCap   |=====================           |
    2697.841     1290     996.0       56    SwPowerCap   |=====================           |
    2749.539     1275     995.8       56    SwPowerCap   |=====================           |
    2800.572     1275     995.8       56    SwPowerCap   |=====================           |
    2862.683     1297     994.7       56    SwPowerCap   |=====================           |
    2913.421     1297     994.4       57    SwPowerCap   |=====================           |
    2963.755     1297     994.4       57    SwPowerCap   |=====================           |
    3014.368     1297     994.6       57    SwPowerCap   |=====================           |
    3065.049     1297     994.6       57    SwPowerCap   |=====================           |
    3115.848     1297     995.3       57    SwPowerCap   |=====================           |
    3166.608     1297     995.3       57    SwPowerCap   |=====================           |
    3217.345     1305     996.2       57    SwPowerCap   |=====================           |
    3267.902     1305     996.2       57    SwPowerCap   |=====================           |
    3318.434     1290     996.0       57    SwPowerCap   |=====================           |
    3368.554     1290     996.0       57    SwPowerCap   |=====================           |
    3418.987     1290     995.1       57    SwPowerCap   |=====================           |
    3469.686     1290     995.1       57    SwPowerCap   |=====================           |
    3520.339     1297     994.6       57    SwPowerCap   |=====================           |
    3571.203     1297     994.6       57    SwPowerCap   |=====================           |
    3621.912     1305     994.5       57    SwPowerCap   |=====================           |
    3672.290     1305     994.5       57    SwPowerCap   |=====================           |
    3776.684     1305     996.8       57    SwPowerCap   |=====================           |
    3827.793     1297     997.7       57    SwPowerCap   |=====================           |
    3878.699     1297     997.7       57    SwPowerCap   |=====================           |
    3929.773     1275     997.6       57    SwPowerCap   |=====================           |
    3980.005     1275     997.6       57    SwPowerCap   |=====================           |
    4030.360     1275     997.9       57    SwPowerCap   |=====================           |
    4081.210     1275     997.9       57    SwPowerCap   |=====================           |
    4131.642     1305     997.8       57    SwPowerCap   |=====================           |
    4182.244     1305     997.8       57    SwPowerCap   |=====================           |
    4233.521     1275     998.0       57    SwPowerCap   |=====================           |
    4284.582     1275     998.0       57    SwPowerCap   |=====================           |
    4335.644     1297     997.4       57    SwPowerCap   |=====================           |
    4386.612     1297     997.4       57    SwPowerCap   |=====================           |
    4437.460     1297     998.1       57    SwPowerCap   |=====================           |
    4487.824     1297     998.1       57    SwPowerCap   |=====================           |
    4538.607     1297     999.7       57    SwPowerCap   |=====================           |
    4588.960     1297     999.7       57    SwPowerCap   |=====================           |
    4639.770     1297     998.8       57    SwPowerCap   |=====================           |
    4690.882     1297     998.8       57    SwPowerCap   |=====================           |
    4741.714     1297     997.1       57    SwPowerCap   |=====================           |
    4792.703     1297     997.1       57    SwPowerCap   |=====================           |
    4843.626     1275     996.4       57    SwPowerCap   |=====================           |
    4894.696     1275     996.4       57    SwPowerCap   |=====================           |
    4945.037     1297     996.8       57    SwPowerCap   |=====================           |
    4995.338     1297     996.8       57    SwPowerCap   |=====================           |
    5046.280     1275     997.4       58    SwPowerCap   |=====================           |
    5096.998     1275     997.4       58    SwPowerCap   |=====================           |
    5147.824     1275     997.5       57    SwPowerCap   |=====================           |
Average Runtime: 6246.88 us
Average Throughput: 1408.08 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 5554.154 ms (109 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5489 J (avg 988.3 W over window)
SM Clock: avg 1198.9 MHz sd 111.7 MHz min 1110 MHz max 1965 MHz
Power: avg 921.9 W min 257.288 W max 1004.55 W
Temp: avg 47.7 C min 34 C max 50 C
Throttle: SwPowerCap

Trace (109 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.118     1965     257.3       34          none   |================================|
      51.832     1965     257.3       34          none   |================================|
     102.727     1215     330.6       43          none   |====================            |
     153.657     1215     330.6       43          none   |====================            |
     206.552     1192     402.4       43    SwPowerCap   |===================             |
     257.396     1192     402.4       43    SwPowerCap   |===================             |
     308.241     1320     479.1       44    SwPowerCap   |=====================           |
     359.120     1320     479.1       44    SwPowerCap   |=====================           |
     410.873     1177     559.1       45    SwPowerCap   |===================             |
     461.595     1177     559.1       45    SwPowerCap   |===================             |
     512.212     1267     635.5       46    SwPowerCap   |=====================           |
     563.021     1267     635.5       46    SwPowerCap   |=====================           |
     613.807     1110     707.6       46    SwPowerCap   |==================              |
     664.610     1110     707.6       46    SwPowerCap   |==================              |
     715.380     1147     781.1       46    SwPowerCap   |===================             |
     766.203     1147     781.1       46    SwPowerCap   |===================             |
     817.108     1170     853.1       46    SwPowerCap   |===================             |
     867.741     1170     853.1       46    SwPowerCap   |===================             |
     918.470     1155     912.6       47    SwPowerCap   |===================             |
     969.091     1155     912.6       47    SwPowerCap   |===================             |
    1019.835     1155     999.9       47    SwPowerCap   |===================             |
    1070.550     1155     999.9       47    SwPowerCap   |===================             |
    1121.321     1170    1003.8       47    SwPowerCap   |===================             |
    1172.082     1170    1003.8       47    SwPowerCap   |===================             |
    1222.906     1192    1004.5       47    SwPowerCap   |===================             |
    1273.748     1192    1004.5       47    SwPowerCap   |===================             |
    1325.630     1260    1001.6       48    SwPowerCap   |=====================           |
    1376.473     1260    1001.6       48    SwPowerCap   |=====================           |
    1427.260     1207     996.9       48    SwPowerCap   |====================            |
    1478.078     1207     996.9       48    SwPowerCap   |====================            |
    1528.788     1170     994.5       48    SwPowerCap   |===================             |
    1579.663     1170     994.5       48    SwPowerCap   |===================             |
    1630.473     1117     993.3       48    SwPowerCap   |==================              |
    1681.289     1117     993.3       48    SwPowerCap   |==================              |
    1732.110     1170     993.2       48    SwPowerCap   |===================             |
    1782.884     1170     993.2       48    SwPowerCap   |===================             |
    1833.848     1177     992.0       48    SwPowerCap   |===================             |
    1884.539     1177     992.0       48    SwPowerCap   |===================             |
    1935.435     1177     991.5       48    SwPowerCap   |===================             |
    1986.140     1177     991.5       48    SwPowerCap   |===================             |
    2037.144     1177     991.2       48    SwPowerCap   |===================             |
    2087.863     1177     991.2       48    SwPowerCap   |===================             |
    2138.879     1177     991.0       48    SwPowerCap   |===================             |
    2189.606     1177     991.0       48    SwPowerCap   |===================             |
    2242.547     1230     991.5       48    SwPowerCap   |====================            |
    2293.244     1230     991.5       48    SwPowerCap   |====================            |
    2345.279     1185     992.0       49    SwPowerCap   |===================             |
    2398.030     1147     992.0       49    SwPowerCap   |===================             |
    2450.007     1147     987.8       48    SwPowerCap   |===================             |
    2500.723     1192     987.0       48    SwPowerCap   |===================             |
    2551.679     1192     987.0       48    SwPowerCap   |===================             |
    2602.466     1215     986.6       49    SwPowerCap   |====================            |
    2653.469     1215     986.6       49    SwPowerCap   |====================            |
    2704.258     1132     990.3       48    SwPowerCap   |==================              |
    2755.215     1132     990.3       48    SwPowerCap   |==================              |
    2805.949     1185     991.2       48    SwPowerCap   |===================             |
    2856.911     1185     991.2       48    SwPowerCap   |===================             |
    2907.640     1170     994.7       49    SwPowerCap   |===================             |
    2958.423     1170     994.7       49    SwPowerCap   |===================             |
    3009.237     1215     995.3       49    SwPowerCap   |====================            |
    3060.056     1215     995.3       49    SwPowerCap   |====================            |
    3110.911     1200     995.9       49    SwPowerCap   |====================            |
    3161.752     1200     995.9       49    SwPowerCap   |====================            |
    3212.642     1147     994.8       48    SwPowerCap   |===================             |
    3263.458     1147     994.8       48    SwPowerCap   |===================             |
    3315.355     1170     995.1       48    SwPowerCap   |===================             |
    3367.191     1170     995.1       48    SwPowerCap   |===================             |
    3417.963     1177     998.2       49    SwPowerCap   |===================             |
    3468.748     1177     998.2       49    SwPowerCap   |===================             |
    3519.468     1237    1000.2       49    SwPowerCap   |====================            |
    3570.334     1237    1000.2       49    SwPowerCap   |====================            |
    3621.158     1237    1002.0       49    SwPowerCap   |====================            |
    3672.036     1237    1002.0       49    SwPowerCap   |====================            |
    3722.851     1147     999.4       48    SwPowerCap   |===================             |
    3773.701     1147     999.4       48    SwPowerCap   |===================             |
    3824.598     1155     999.4       49    SwPowerCap   |===================             |
    3876.432     1155     999.4       49    SwPowerCap   |===================             |
    3927.233     1170     997.7       49    SwPowerCap   |===================             |
    3977.946     1170     997.7       49    SwPowerCap   |===================             |
    4028.758     1155     997.1       49    SwPowerCap   |===================             |
    4079.529     1155     997.1       49    SwPowerCap   |===================             |
    4130.343     1215     996.5       49    SwPowerCap   |====================            |
    4181.154     1215     996.5       49    SwPowerCap   |====================            |
    4231.962     1185     999.7       49    SwPowerCap   |===================             |
    4282.704     1185     999.7       49    SwPowerCap   |===================             |
    4334.536     1215    1000.1       49    SwPowerCap   |====================            |
    4385.397     1215    1000.1       49    SwPowerCap   |====================            |
    4436.200     1237     999.0       49    SwPowerCap   |====================            |
    4487.052     1237     999.0       49    SwPowerCap   |====================            |
    4537.832     1207     999.8       49    SwPowerCap   |====================            |
    4588.664     1207     999.8       49    SwPowerCap   |====================            |
    4639.464     1177     998.0       49    SwPowerCap   |===================             |
    4690.289     1177     998.0       49    SwPowerCap   |===================             |
    4741.137     1177     998.5       49    SwPowerCap   |===================             |
    4791.971     1177     998.5       49    SwPowerCap   |===================             |
    4842.987     1177     997.3       49    SwPowerCap   |===================             |
    4893.781     1177     997.3       49    SwPowerCap   |===================             |
    4944.689     1147     996.4       49    SwPowerCap   |===================             |
    4995.419     1147     996.4       49    SwPowerCap   |===================             |
    5046.204     1170     997.3       49    SwPowerCap   |===================             |
    5096.989     1170     997.3       49    SwPowerCap   |===================             |
    5147.872     1200     999.0       49    SwPowerCap   |====================            |
    5198.708     1237     999.0       49    SwPowerCap   |====================            |
    5249.524     1237     996.1       50    SwPowerCap   |====================            |
    5300.283     1170     997.6       50    SwPowerCap   |===================             |
    5351.089     1170     997.6       49    SwPowerCap   |===================             |
    5401.883     1117     996.5       49    SwPowerCap   |==================              |
    5452.652     1117     996.5       49    SwPowerCap   |==================              |
    5503.465     1132     994.0       49    SwPowerCap   |==================              |
Average Runtime: 6663.13 us
Average Throughput: 1320.11 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 5384.472 ms (106 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5356 J (avg 994.8 W over window)
SM Clock: avg 1265.6 MHz sd 102.9 MHz min 1072 MHz max 1965 MHz
Power: avg 919.7 W min 261.897 W max 997.986 W
Temp: avg 61.5 C min 48 C max 63 C
Throttle: SwPowerCap

Trace (106 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.106     1965     261.9       48          none   |================================|
      52.208     1965     261.9       48          none   |================================|
     102.929     1252     341.0       54    SwPowerCap   |====================            |
     153.736     1252     341.0       54    SwPowerCap   |====================            |
     204.504     1252     418.3       57    SwPowerCap   |====================            |
     255.310     1252     418.3       57    SwPowerCap   |====================            |
     306.104     1312     496.6       58    SwPowerCap   |=====================           |
     356.886     1312     496.6       58    SwPowerCap   |=====================           |
     407.648     1327     574.7       60    SwPowerCap   |======================          |
     458.365     1327     574.7       60    SwPowerCap   |======================          |
     509.147     1072     647.6       60    SwPowerCap   |=================               |
     559.823     1072     647.6       60    SwPowerCap   |=================               |
     610.605     1252     700.5       59    SwPowerCap   |====================            |
     661.337     1252     700.5       59    SwPowerCap   |====================            |
     712.104     1252     788.1       60    SwPowerCap   |====================            |
     762.887     1252     788.1       60    SwPowerCap   |====================            |
     813.637     1245     846.1       60    SwPowerCap   |====================            |
     864.430     1245     846.1       60    SwPowerCap   |====================            |
     915.142     1290     933.0       61    SwPowerCap   |=====================           |
     965.903     1290     933.0       61    SwPowerCap   |=====================           |
    1016.581     1275     993.1       61    SwPowerCap   |=====================           |
    1067.449     1275     993.1       61    SwPowerCap   |=====================           |
    1118.188     1275     998.0       61    SwPowerCap   |=====================           |
    1169.016     1275     998.0       61    SwPowerCap   |=====================           |
    1219.842     1275     997.9       61    SwPowerCap   |=====================           |
    1270.632     1275     997.9       61    SwPowerCap   |=====================           |
    1321.421     1222     996.4       61    SwPowerCap   |====================            |
    1372.209     1222     996.4       61    SwPowerCap   |====================            |
    1423.034     1290     989.1       61    SwPowerCap   |=====================           |
    1473.775     1290     989.1       61    SwPowerCap   |=====================           |
    1524.582     1252     987.3       62    SwPowerCap   |====================            |
    1575.260     1252     987.3       62    SwPowerCap   |====================            |
    1626.048     1252     991.9       62    SwPowerCap   |====================            |
    1676.776     1252     991.9       62    SwPowerCap   |====================            |
    1727.594     1282     994.1       62    SwPowerCap   |=====================           |
    1778.390     1282     994.1       62    SwPowerCap   |=====================           |
    1829.184     1267     994.7       62    SwPowerCap   |=====================           |
    1879.982     1267     994.7       62    SwPowerCap   |=====================           |
    1930.734     1275     994.3       62    SwPowerCap   |=====================           |
    1981.506     1275     994.3       62    SwPowerCap   |=====================           |
    2032.330     1297     993.5       62    SwPowerCap   |=====================           |
    2083.127     1297     993.5       62    SwPowerCap   |=====================           |
    2133.832     1237     993.8       62    SwPowerCap   |====================            |
    2184.629     1237     993.8       62    SwPowerCap   |====================            |
    2235.450     1252     993.6       62    SwPowerCap   |====================            |
    2286.244     1252     993.6       62    SwPowerCap   |====================            |
    2337.044     1267     993.0       62    SwPowerCap   |=====================           |
    2387.831     1267     993.0       62    SwPowerCap   |=====================           |
    2438.651     1222     993.3       62    SwPowerCap   |====================            |
    2489.395     1222     993.3       62    SwPowerCap   |====================            |
    2540.147     1252     992.8       62    SwPowerCap   |====================            |
    2590.782     1252     992.8       62    SwPowerCap   |====================            |
    2641.667     1275     992.6       62    SwPowerCap   |=====================           |
    2692.315     1275     992.6       62    SwPowerCap   |=====================           |
    2743.280     1252     994.3       63    SwPowerCap   |====================            |
    2793.902     1252     994.3       63    SwPowerCap   |====================            |
    2844.863     1252     993.5       62    SwPowerCap   |====================            |
    2895.505     1222     993.5       62    SwPowerCap   |====================            |
    2946.403     1222     994.0       62    SwPowerCap   |====================            |
    2997.045     1267     994.0       62    SwPowerCap   |=====================           |
    3047.898     1267     993.1       62    SwPowerCap   |=====================           |
    3098.569     1260     991.3       62    SwPowerCap   |=====================           |
    3149.469     1260     991.3       62    SwPowerCap   |=====================           |
    3200.125     1252     993.2       63    SwPowerCap   |====================            |
    3251.049     1252     993.2       63    SwPowerCap   |====================            |
    3301.653     1252     992.1       62    SwPowerCap   |====================            |
    3352.600     1252     992.1       62    SwPowerCap   |====================            |
    3403.243     1290     992.7       62    SwPowerCap   |=====================           |
    3454.122     1290     992.7       62    SwPowerCap   |=====================           |
    3504.776     1252     993.4       63    SwPowerCap   |====================            |
    3555.605     1252     993.4       63    SwPowerCap   |====================            |
    3606.253     1222     994.9       63    SwPowerCap   |====================            |
    3657.108     1222     994.9       63    SwPowerCap   |====================            |
    3707.794     1252     992.2       63    SwPowerCap   |====================            |
    3757.866     1252     992.2       63    SwPowerCap   |====================            |
    3808.573     1222     992.9       63    SwPowerCap   |====================            |
    3859.564     1222     992.9       63    SwPowerCap   |====================            |
    3910.270     1252     993.5       63    SwPowerCap   |====================            |
    3961.184     1252     993.5       63    SwPowerCap   |====================            |
    4011.851     1252     993.6       63    SwPowerCap   |====================            |
    4062.878     1252     993.6       63    SwPowerCap   |====================            |
    4113.567     1222     994.6       63    SwPowerCap   |====================            |
    4164.506     1222     994.6       63    SwPowerCap   |====================            |
    4215.213     1237     993.9       63    SwPowerCap   |====================            |
    4266.150     1237     993.9       63    SwPowerCap   |====================            |
    4316.861     1252     993.4       63    SwPowerCap   |====================            |
    4367.843     1252     993.4       63    SwPowerCap   |====================            |
    4419.568     1290     995.3       63    SwPowerCap   |=====================           |
    4470.472     1290     995.3       63    SwPowerCap   |=====================           |
    4521.137     1245     996.5       63    SwPowerCap   |====================            |
    4571.911     1245     996.5       63    SwPowerCap   |====================            |
    4622.566     1237     995.2       63    SwPowerCap   |====================            |
    4673.430     1237     995.2       63    SwPowerCap   |====================            |
    4724.102     1222     996.0       63    SwPowerCap   |====================            |
    4775.033     1222     996.0       63    SwPowerCap   |====================            |
    4825.657     1237     996.1       63    SwPowerCap   |====================            |
    4876.651     1237     996.1       63    SwPowerCap   |====================            |
    4927.304     1222     994.8       63    SwPowerCap   |====================            |
    4978.165     1222     994.8       63    SwPowerCap   |====================            |
    5028.929     1222     995.0       63    SwPowerCap   |====================            |
    5079.752     1222     995.0       63    SwPowerCap   |====================            |
    5130.512     1252     995.1       63    SwPowerCap   |====================            |
    5181.323     1252     995.1       63    SwPowerCap   |====================            |
    5232.089     1252     994.4       63    SwPowerCap   |====================            |
    5282.847     1252     994.4       63    SwPowerCap   |====================            |
    5333.636     1252     995.8       63    SwPowerCap   |====================            |
Average Runtime: 6490.14 us
Average Throughput: 1355.3 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 5263.392 ms (103 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5232 J (avg 994.1 W over window)
SM Clock: avg 1223.9 MHz sd 132.7 MHz min 1155 MHz max 1965 MHz
Power: avg 916.2 W min 261.167 W max 1016.95 W
Temp: avg 52.9 C min 39 C max 55 C
Throttle: SwPowerCap

Trace (103 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.131     1965     261.2       39          none   |================================|
      51.420     1965     291.2       39          none   |================================|
     102.068     1965     291.2       39          none   |================================|
     153.933     1237     360.9       48          none   |====================            |
     204.747     1237     360.9       48          none   |====================            |
     254.788     1297     437.9       49    SwPowerCap   |=====================           |
     305.611     1297     437.9       49    SwPowerCap   |=====================           |
     356.481     1237     512.7       50    SwPowerCap   |====================            |
     407.322     1237     512.7       50    SwPowerCap   |====================            |
     458.171     1282     604.9       51    SwPowerCap   |=====================           |
     509.059     1282     604.9       51    SwPowerCap   |=====================           |
     559.901     1237     663.9       52    SwPowerCap   |====================            |
     610.818     1237     663.9       52    SwPowerCap   |====================            |
     661.671     1170     740.2       51    SwPowerCap   |===================             |
     712.567     1170     740.2       51    SwPowerCap   |===================             |
     763.355     1207     806.3       52    SwPowerCap   |====================            |
     814.253     1207     806.3       52    SwPowerCap   |====================            |
     865.055     1155     891.8       52    SwPowerCap   |===================             |
     915.944     1155     891.8       52    SwPowerCap   |===================             |
     966.861     1230     966.9       53    SwPowerCap   |====================            |
    1017.701     1230     966.9       53    SwPowerCap   |====================            |
    1068.628     1170    1016.9       53    SwPowerCap   |===================             |
    1119.323     1170    1016.9       53    SwPowerCap   |===================             |
    1170.269     1185     999.7       53    SwPowerCap   |===================             |
    1221.036     1185     999.7       53    SwPowerCap   |===================             |
    1271.083     1207     999.8       53    SwPowerCap   |====================            |
    1322.019     1207     999.8       53    SwPowerCap   |====================            |
    1372.990     1170     995.4       53    SwPowerCap   |===================             |
    1423.944     1170     995.4       53    SwPowerCap   |===================             |
    1474.946     1170     992.4       53    SwPowerCap   |===================             |
    1525.905     1170     992.4       53    SwPowerCap   |===================             |
    1576.869     1222     988.9       53    SwPowerCap   |====================            |
    1627.847     1222     988.9       53    SwPowerCap   |====================            |
    1678.746     1170     990.0       53    SwPowerCap   |===================             |
    1729.759     1170     990.0       53    SwPowerCap   |===================             |
    1801.108     1170     992.3       53    SwPowerCap   |===================             |
    1852.168     1215     995.9       53    SwPowerCap   |====================            |
    1903.080     1215     995.9       53    SwPowerCap   |====================            |
    1953.978     1170     996.4       53    SwPowerCap   |===================             |
    2005.108     1170     996.4       53    SwPowerCap   |===================             |
    2056.016     1207     994.4       53    SwPowerCap   |====================            |
    2106.075     1207     994.4       53    SwPowerCap   |====================            |
    2156.942     1207     995.6       54    SwPowerCap   |====================            |
    2207.152     1207     995.6       54    SwPowerCap   |====================            |
    2258.207     1207     993.8       54    SwPowerCap   |====================            |
    2308.382     1207     993.8       54    SwPowerCap   |====================            |
    2359.231     1177     994.6       54    SwPowerCap   |===================             |
    2410.259     1177     994.6       54    SwPowerCap   |===================             |
    2461.122     1192     996.1       54    SwPowerCap   |===================             |
    2511.167     1192     996.1       54    SwPowerCap   |===================             |
    2562.066     1177     996.8       54    SwPowerCap   |===================             |
    2613.177     1177     996.8       54    SwPowerCap   |===================             |
    2664.005     1185     997.2       54    SwPowerCap   |===================             |
    2714.106     1185     997.2       54    SwPowerCap   |===================             |
    2764.969     1170     997.2       54    SwPowerCap   |===================             |
    2816.057     1170     997.2       54    SwPowerCap   |===================             |
    2866.909     1192     995.5       54    SwPowerCap   |===================             |
    2918.013     1192     995.5       54    SwPowerCap   |===================             |
    2968.867     1200     993.8       54    SwPowerCap   |====================            |
    3019.039     1200     993.8       54    SwPowerCap   |====================            |
    3069.780     1207     994.0       54    SwPowerCap   |====================            |
    3120.803     1207     994.0       54    SwPowerCap   |====================            |
    3171.548     1192     995.0       54    SwPowerCap   |===================             |
    3224.719     1192     995.0       54    SwPowerCap   |===================             |
    3275.822     1170     994.9       54    SwPowerCap   |===================             |
    3326.800     1170     994.9       54    SwPowerCap   |===================             |
    3377.708     1192     993.8       54    SwPowerCap   |===================             |
    3428.654     1192     993.8       54    SwPowerCap   |===================             |
    3479.513     1185     993.5       54    SwPowerCap   |===================             |
    3530.556     1185     993.5       54    SwPowerCap   |===================             |
    3581.452     1207     994.0       54    SwPowerCap   |====================            |
    3632.442     1207     994.0       54    SwPowerCap   |====================            |
    3683.454     1207     994.4       54    SwPowerCap   |====================            |
    3734.308     1215     994.7       54    SwPowerCap   |====================            |
    3785.274     1215     994.7       54    SwPowerCap   |====================            |
    3836.054     1192     995.9       54    SwPowerCap   |===================             |
    3886.985     1192     995.9       54    SwPowerCap   |===================             |
    3937.802     1207     994.2       54    SwPowerCap   |====================            |
    3988.795     1207     994.2       54    SwPowerCap   |====================            |
    4039.714     1170     994.0       54    SwPowerCap   |===================             |
    4090.746     1170     994.0       54    SwPowerCap   |===================             |
    4141.757     1170     992.5       54    SwPowerCap   |===================             |
    4192.653     1170     992.5       54    SwPowerCap   |===================             |
    4243.590     1215     991.3       54    SwPowerCap   |====================            |
    4294.536     1215     991.3       54    SwPowerCap   |====================            |
    4345.544     1170     991.0       54    SwPowerCap   |===================             |
    4396.451     1170     991.0       54    SwPowerCap   |===================             |
    4447.484     1200     990.6       54    SwPowerCap   |====================            |
    4498.414     1200     990.6       54    SwPowerCap   |====================            |
    4549.420     1222     991.4       55    SwPowerCap   |====================            |
    4600.409     1222     991.4       55    SwPowerCap   |====================            |
    4651.443     1185     990.7       54    SwPowerCap   |===================             |
    4702.386     1185     990.7       54    SwPowerCap   |===================             |
    4753.384     1192     991.3       55    SwPowerCap   |===================             |
    4804.383     1192     991.3       55    SwPowerCap   |===================             |
    4855.281     1177     991.4       55    SwPowerCap   |===================             |
    4906.318     1177     991.4       55    SwPowerCap   |===================             |
    4957.160     1185     993.0       55    SwPowerCap   |===================             |
    5008.191     1185     993.0       55    SwPowerCap   |===================             |
    5059.154     1290     993.0       55    SwPowerCap   |=====================           |
    5110.211     1290     993.0       55    SwPowerCap   |=====================           |
    5161.185     1305     993.0       55    SwPowerCap   |=====================           |
    5212.232     1305     993.0       55    SwPowerCap   |=====================           |
Average Runtime: 6313.73 us
Average Throughput: 1393.17 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 5451.237 ms (107 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5440 J (avg 998.0 W over window)
SM Clock: avg 1174.7 MHz sd 144.1 MHz min 982 MHz max 1965 MHz
Power: avg 925.6 W min 257.726 W max 1027.09 W
Temp: avg 52.4 C min 38 C max 54 C
Throttle: SwPowerCap

Trace (107 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.286     1965     257.7       38          none   |================================|
      55.129     1965     257.7       38          none   |================================|
     105.523     1792     350.9       47          none   |=============================   |
     156.527     1792     350.9       47          none   |=============================   |
     206.698     1155     425.8       48    SwPowerCap   |===================             |
     257.183     1155     425.8       48    SwPowerCap   |===================             |
     307.338     1230     507.7       50    SwPowerCap   |====================            |
     357.476     1230     507.7       50    SwPowerCap   |====================            |
     407.766     1192     583.6       50    SwPowerCap   |===================             |
     458.185     1192     583.6       50    SwPowerCap   |===================             |
     508.551     1222     667.5       51    SwPowerCap   |====================            |
     559.521     1222     667.5       51    SwPowerCap   |====================            |
     609.755      982     729.4       50    SwPowerCap   |================                |
     660.053      982     729.4       50    SwPowerCap   |================                |
     710.202     1155     809.9       51    SwPowerCap   |===================             |
     760.614     1155     809.9       51    SwPowerCap   |===================             |
     843.207     1170     881.6       52    SwPowerCap   |===================             |
     893.507     1170     881.6       52    SwPowerCap   |===================             |
     944.187     1072     955.1       51    SwPowerCap   |=================               |
     994.498     1072     955.1       51    SwPowerCap   |=================               |
    1045.198     1192    1027.1       53    SwPowerCap   |===================             |
    1095.433     1192    1027.1       53    SwPowerCap   |===================             |
    1146.472     1110    1013.6       52    SwPowerCap   |==================              |
    1197.408     1110    1013.6       52    SwPowerCap   |==================              |
    1247.872     1147    1012.4       52    SwPowerCap   |===================             |
    1298.146     1147    1012.4       52    SwPowerCap   |===================             |
    1348.503     1155    1007.0       52    SwPowerCap   |===================             |
    1398.826     1155    1007.0       52    SwPowerCap   |===================             |
    1449.687     1147    1001.9       53    SwPowerCap   |===================             |
    1500.164     1147    1001.9       53    SwPowerCap   |===================             |
    1550.459     1155     994.3       53    SwPowerCap   |===================             |
    1600.738     1155     994.3       53    SwPowerCap   |===================             |
    1651.770     1170     991.7       53    SwPowerCap   |===================             |
    1702.488     1155     991.7       53    SwPowerCap   |===================             |
    1752.937     1155     998.3       53    SwPowerCap   |===================             |
    1803.011     1125     998.3       53    SwPowerCap   |==================              |
    1853.833     1125     999.5       53    SwPowerCap   |==================              |
    1904.408     1110     999.5       53    SwPowerCap   |==================              |
    1955.511     1110     998.3       53    SwPowerCap   |==================              |
    2005.760     1162     999.9       53    SwPowerCap   |===================             |
    2056.045     1162     999.9       53    SwPowerCap   |===================             |
    2106.268     1132     992.4       53    SwPowerCap   |==================              |
    2156.744     1132     992.4       53    SwPowerCap   |==================              |
    2207.827     1117     993.1       53    SwPowerCap   |==================              |
    2258.302     1117     993.1       53    SwPowerCap   |==================              |
    2309.423     1155     992.1       53    SwPowerCap   |===================             |
    2360.386     1155     992.1       53    SwPowerCap   |===================             |
    2410.708     1155     992.9       53    SwPowerCap   |===================             |
    2461.116     1155     992.9       53    SwPowerCap   |===================             |
    2511.482     1132     993.6       53    SwPowerCap   |==================              |
    2562.047     1132     993.6       53    SwPowerCap   |==================              |
    2622.339     1170     992.8       53    SwPowerCap   |===================             |
    2672.457     1170     992.8       53    SwPowerCap   |===================             |
    2723.242     1155     991.6       53    SwPowerCap   |===================             |
    2774.011     1155     991.6       53    SwPowerCap   |===================             |
    2824.173     1147     992.2       53    SwPowerCap   |===================             |
    2874.841     1147     992.2       53    SwPowerCap   |===================             |
    2925.184     1132     993.4       53    SwPowerCap   |==================              |
    2976.183     1132     993.4       53    SwPowerCap   |==================              |
    3026.577     1170     993.9       53    SwPowerCap   |===================             |
    3077.156     1170     993.9       53    SwPowerCap   |===================             |
    3127.384     1155     993.8       53    SwPowerCap   |===================             |
    3178.467     1155     993.8       53    SwPowerCap   |===================             |
    3228.612     1155     994.7       53    SwPowerCap   |===================             |
    3279.913     1155     994.7       53    SwPowerCap   |===================             |
    3330.199     1162     995.1       53    SwPowerCap   |===================             |
    3381.133     1162     995.1       53    SwPowerCap   |===================             |
    3431.443     1147     995.4       53    SwPowerCap   |===================             |
    3481.547     1147     995.4       53    SwPowerCap   |===================             |
    3531.833     1147     994.0       53    SwPowerCap   |===================             |
    3581.940     1147     994.0       53    SwPowerCap   |===================             |
    3632.871     1170     994.2       53    SwPowerCap   |===================             |
    3683.884     1170     994.2       53    SwPowerCap   |===================             |
    3734.191     1117     995.5       53    SwPowerCap   |==================              |
    3785.047     1117     995.5       53    SwPowerCap   |==================              |
    3835.416     1147     993.5       53    SwPowerCap   |===================             |
    3886.389     1147     993.5       53    SwPowerCap   |===================             |
    3936.735     1132     994.3       53    SwPowerCap   |==================              |
    3987.645     1132     994.3       53    SwPowerCap   |==================              |
    4038.043     1162     996.0       53    SwPowerCap   |===================             |
    4088.287     1162     996.0       53    SwPowerCap   |===================             |
    4138.448     1200     994.0       54    SwPowerCap   |====================            |
    4188.920     1200     994.0       54    SwPowerCap   |====================            |
    4239.234     1110     992.5       53    SwPowerCap   |==================              |
    4289.603     1110     992.5       53    SwPowerCap   |==================              |
    4340.167     1155     993.0       53    SwPowerCap   |===================             |
    4390.438     1155     993.0       53    SwPowerCap   |===================             |
    4440.775     1162     995.0       54    SwPowerCap   |===================             |
    4491.008     1162     995.0       54    SwPowerCap   |===================             |
    4541.184     1147     995.8       54    SwPowerCap   |===================             |
    4591.611     1147     995.8       54    SwPowerCap   |===================             |
    4642.135     1140     994.0       54    SwPowerCap   |===================             |
    4692.457     1140     994.0       54    SwPowerCap   |===================             |
    4742.765     1140     993.6       54    SwPowerCap   |===================             |
    4793.546     1140     993.6       54    SwPowerCap   |===================             |
    4843.853     1155     994.3       54    SwPowerCap   |===================             |
    4894.522     1155     994.3       54    SwPowerCap   |===================             |
    4944.755     1132     993.0       54    SwPowerCap   |==================              |
    4995.352     1132     993.0       54    SwPowerCap   |==================              |
    5046.280     1110     994.3       54    SwPowerCap   |==================              |
    5097.145     1110     994.3       54    SwPowerCap   |==================              |
    5147.298     1185     995.4       54    SwPowerCap   |===================             |
    5198.417     1185     995.4       54    SwPowerCap   |===================             |
    5248.753     1140     997.1       54    SwPowerCap   |===================             |
    5299.070     1140     997.1       54    SwPowerCap   |===================             |
    5349.426     1132     997.4       54    SwPowerCap   |==================              |
    5400.180     1132     997.4       54    SwPowerCap   |==================              |
Average Runtime: 6530.31 us
Average Throughput: 1346.96 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 76 / 72, task rows: 33 / 31
Allocated device memory
Initialized device memory
Window: 5331.382 ms (105 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5321 J (avg 998.1 W over window)
SM Clock: avg 1291.9 MHz sd 119.8 MHz min 1080 MHz max 1965 MHz
Power: avg 916.6 W min 205.872 W max 1011.38 W
Temp: avg 41.9 C min 26 C max 44 C
Throttle: SwPowerCap

Trace (105 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.168     1965     205.9       26          none   |================================|
      51.991     1965     205.9       26          none   |================================|
     102.832     1965     266.3       31          none   |================================|
     153.877     1282     266.3       31          none   |=====================           |
     204.710     1282     353.7       36    SwPowerCap   |=====================           |
     255.786     1327     353.7       36    SwPowerCap   |======================          |
     306.597     1327     437.3       38    SwPowerCap   |======================          |
     356.648     1312     507.0       39    SwPowerCap   |=====================           |
     407.494     1312     507.0       39    SwPowerCap   |=====================           |
     458.524     1290     608.1       40    SwPowerCap   |=====================           |
     509.397     1290     608.1       40    SwPowerCap   |=====================           |
     560.418     1080     670.3       39    SwPowerCap   |==================              |
     611.277     1080     670.3       39    SwPowerCap   |==================              |
     661.380     1245     759.0       40    SwPowerCap   |====================            |
     712.126     1245     759.0       40    SwPowerCap   |====================            |
     762.168     1267     833.9       41    SwPowerCap   |=====================           |
     812.952     1267     833.9       41    SwPowerCap   |=====================           |
     864.000     1290     907.8       41    SwPowerCap   |=====================           |
     914.740     1290     907.8       41    SwPowerCap   |=====================           |
     965.748     1290     983.7       41    SwPowerCap   |=====================           |
    1016.438     1290     983.7       41    SwPowerCap   |=====================           |
    1067.433     1267    1011.4       42    SwPowerCap   |=====================           |
    1118.162     1267    1011.4       42    SwPowerCap   |=====================           |
    1169.049     1282     998.8       42    SwPowerCap   |=====================           |
    1219.762     1282     998.8       42    SwPowerCap   |=====================           |
    1270.768     1282     995.9       42    SwPowerCap   |=====================           |
    1321.492     1282     995.9       42    SwPowerCap   |=====================           |
    1372.462     1290     992.1       42    SwPowerCap   |=====================           |
    1423.209     1290     992.1       42    SwPowerCap   |=====================           |
    1474.071     1275     986.8       42    SwPowerCap   |=====================           |
    1524.817     1275     986.8       42    SwPowerCap   |=====================           |
    1574.885     1290     991.2       42    SwPowerCap   |=====================           |
    1625.642     1290     991.2       42    SwPowerCap   |=====================           |
    1676.736     1252     994.7       42    SwPowerCap   |====================            |
    1727.491     1252     994.7       42    SwPowerCap   |====================            |
    1777.528     1282     995.7       42    SwPowerCap   |=====================           |
    1828.364     1282     995.7       42    SwPowerCap   |=====================           |
    1878.460     1267     996.7       42    SwPowerCap   |=====================           |
    1929.287     1267     996.7       42    SwPowerCap   |=====================           |
    1979.365     1267     996.2       42    SwPowerCap   |=====================           |
    2030.196     1267     996.2       42    SwPowerCap   |=====================           |
    2080.247     1282     995.1       42    SwPowerCap   |=====================           |
    2131.025     1282     995.1       42    SwPowerCap   |=====================           |
    2182.061     1290     996.0       42    SwPowerCap   |=====================           |
    2232.964     1290     996.0       42    SwPowerCap   |=====================           |
    2284.053     1245     995.4       42    SwPowerCap   |====================            |
    2334.895     1245     995.4       42    SwPowerCap   |====================            |
    2384.961     1267     994.9       43    SwPowerCap   |=====================           |
    2435.783     1267     994.9       43    SwPowerCap   |=====================           |
    2486.811     1290     994.5       43    SwPowerCap   |=====================           |
    2537.647     1290     994.5       43    SwPowerCap   |=====================           |
    2587.885     1290     994.5       43    SwPowerCap   |=====================           |
    2638.735     1290     994.5       43    SwPowerCap   |=====================           |
    2689.785     1267     994.5       43    SwPowerCap   |=====================           |
    2740.650     1267     994.5       43    SwPowerCap   |=====================           |
    2790.737     1290     994.8       43    SwPowerCap   |=====================           |
    2841.572     1290     994.8       43    SwPowerCap   |=====================           |
    2891.651     1267     995.2       43    SwPowerCap   |=====================           |
    2942.411     1267     995.2       43    SwPowerCap   |=====================           |
    2993.439     1260     994.6       43    SwPowerCap   |=====================           |
    3044.235     1260     994.6       43    SwPowerCap   |=====================           |
    3095.266     1290     995.1       43    SwPowerCap   |=====================           |
    3145.992     1290     995.1       43    SwPowerCap   |=====================           |
    3197.000     1252     995.0       43    SwPowerCap   |====================            |
    3247.755     1252     995.0       43    SwPowerCap   |====================            |
    3297.790     1290     995.0       43    SwPowerCap   |=====================           |
    3348.497     1290     995.0       43    SwPowerCap   |=====================           |
    3399.462     1252     995.6       43    SwPowerCap   |====================            |
    3450.200     1252     995.6       43    SwPowerCap   |====================            |
    3501.059     1290     996.2       43    SwPowerCap   |=====================           |
    3551.802     1290     996.2       43    SwPowerCap   |=====================           |
    3602.799     1267     996.0       43    SwPowerCap   |=====================           |
    3653.523     1267     996.0       43    SwPowerCap   |=====================           |
    3704.512     1222     995.5       43    SwPowerCap   |====================            |
    3755.224     1222     995.5       43    SwPowerCap   |====================            |
    3806.223     1267     995.0       43    SwPowerCap   |=====================           |
    3856.960     1282     995.0       43    SwPowerCap   |=====================           |
    3907.933     1282     994.5       43    SwPowerCap   |=====================           |
    3958.649     1282     994.5       43    SwPowerCap   |=====================           |
    4009.646     1282     995.0       43    SwPowerCap   |=====================           |
    4060.360     1290     994.6       43    SwPowerCap   |=====================           |
    4111.227     1290     994.6       43    SwPowerCap   |=====================           |
    4162.049     1252     994.1       44    SwPowerCap   |====================            |
    4212.904     1252     994.1       44    SwPowerCap   |====================            |
    4263.781     1290     994.1       44    SwPowerCap   |=====================           |
    4314.647     1290     994.1       44    SwPowerCap   |=====================           |
    4365.549     1267     994.7       44    SwPowerCap   |=====================           |
    4416.366     1267     994.7       44    SwPowerCap   |=====================           |
    4467.237     1282     994.6       44    SwPowerCap   |=====================           |
    4517.985     1282     994.6       44    SwPowerCap   |=====================           |
    4568.952     1267     993.9       44    SwPowerCap   |=====================           |
    4619.649     1267     993.9       44    SwPowerCap   |=====================           |
    4670.644     1282     996.3       44    SwPowerCap   |=====================           |
    4721.378     1282     996.3       44    SwPowerCap   |=====================           |
    4772.399     1267     996.2       44    SwPowerCap   |=====================           |
    4823.092     1267     996.2       44    SwPowerCap   |=====================           |
    4874.107     1267     996.1       44    SwPowerCap   |=====================           |
    4924.854     1267     996.1       44    SwPowerCap   |=====================           |
    4975.797     1290     996.6       44    SwPowerCap   |=====================           |
    5026.548     1290     996.6       44    SwPowerCap   |=====================           |
    5077.378     1275     997.0       44    SwPowerCap   |=====================           |
    5128.083     1275     997.0       44    SwPowerCap   |=====================           |
    5179.044     1275     997.5       44    SwPowerCap   |=====================           |
    5229.755     1275     997.5       44    SwPowerCap   |=====================           |
    5280.793     1260     997.4       44    SwPowerCap   |=====================           |
Average Runtime: 6371.4 us
Average Throughput: 1380.56 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 5543.731 ms (107 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5505 J (avg 993.1 W over window)
SM Clock: avg 1225.2 MHz sd 130.6 MHz min 1117 MHz max 1965 MHz
Power: avg 917.0 W min 255.37 W max 1018.2 W
Temp: avg 46.6 C min 34 C max 48 C
Throttle: SwPowerCap

Trace (107 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.138     1965     255.4       34          none   |================================|
      51.247     1965     281.7       34          none   |================================|
     102.069     1965     281.7       34          none   |================================|
     152.957     1260     369.0       42    SwPowerCap   |=====================           |
     203.836     1260     369.0       42    SwPowerCap   |=====================           |
     255.773     1290     449.0       43    SwPowerCap   |=====================           |
     306.718     1290     449.0       43    SwPowerCap   |=====================           |
     357.582     1282     526.9       45    SwPowerCap   |=====================           |
     408.547     1282     526.9       45    SwPowerCap   |=====================           |
     459.363     1252     605.5       45    SwPowerCap   |====================            |
     510.301     1252     605.5       45    SwPowerCap   |====================            |
     561.197     1170     680.2       46    SwPowerCap   |===================             |
     612.138     1170     680.2       46    SwPowerCap   |===================             |
     663.124     1155     739.1       45    SwPowerCap   |===================             |
     714.020     1155     739.1       45    SwPowerCap   |===================             |
     774.251     1177     811.7       46    SwPowerCap   |===================             |
     825.093     1177     811.7       46    SwPowerCap   |===================             |
     883.135     1132     895.1       46    SwPowerCap   |==================              |
     933.867     1132     895.1       46    SwPowerCap   |==================              |
     984.797     1207     966.1       46    SwPowerCap   |====================            |
    1035.529     1207     966.1       46    SwPowerCap   |====================            |
    1086.542     1170    1018.2       46    SwPowerCap   |===================             |
    1137.271     1170    1018.2       46    SwPowerCap   |===================             |
    1188.243     1192    1005.0       46    SwPowerCap   |===================             |
    1238.966     1192    1005.0       46    SwPowerCap   |===================             |
    1289.919     1230     999.2       46    SwPowerCap   |====================            |
    1340.632     1230     999.2       46    SwPowerCap   |====================            |
    1391.557     1185     994.8       47    SwPowerCap   |===================             |
    1442.272     1162     994.8       47    SwPowerCap   |===================             |
    1493.172     1162     991.5       46    SwPowerCap   |===================             |
    1543.911     1207     988.7       46    SwPowerCap   |====================            |
    1594.918     1207     988.7       47    SwPowerCap   |====================            |
    1671.071     1117     991.4       47    SwPowerCap   |==================              |
    1722.016     1117     991.4       47    SwPowerCap   |==================              |
    1773.064     1230     992.6       47    SwPowerCap   |====================            |
    1823.959     1230     992.6       47    SwPowerCap   |====================            |
    1874.866     1222     993.7       47    SwPowerCap   |====================            |
    1925.729     1222     993.7       47    SwPowerCap   |====================            |
    1976.641     1155     994.5       47    SwPowerCap   |===================             |
    2027.422     1155     994.5       47    SwPowerCap   |===================             |
    2078.309     1170     993.2       47    SwPowerCap   |===================             |
    2129.134     1170     993.2       47    SwPowerCap   |===================             |
    2180.059     1185     993.8       47    SwPowerCap   |===================             |
    2230.964     1185     993.8       47    SwPowerCap   |===================             |
    2282.893     1230     994.7       47    SwPowerCap   |====================            |
    2333.767     1230     994.7       47    SwPowerCap   |====================            |
    2384.613     1170     994.1       47    SwPowerCap   |===================             |
    2437.418     1170     994.1       47    SwPowerCap   |===================             |
    2488.343     1222     993.8       47    SwPowerCap   |====================            |
    2539.105     1222     993.8       47    SwPowerCap   |====================            |
    2590.076     1170     995.1       47    SwPowerCap   |===================             |
    2640.750     1170     995.1       47    SwPowerCap   |===================             |
    2693.725     1147     994.1       47    SwPowerCap   |===================             |
    2745.490     1207     992.9       47    SwPowerCap   |====================            |
    2796.580     1207     992.9       47    SwPowerCap   |====================            |
    2847.245     1230     993.3       47    SwPowerCap   |====================            |
    2898.106     1230     993.3       47    SwPowerCap   |====================            |
    2948.811     1215     994.0       47    SwPowerCap   |====================            |
    2999.664     1215     994.0       47    SwPowerCap   |====================            |
    3050.310     1192     996.9       47    SwPowerCap   |===================             |
    3101.300     1192     996.9       47    SwPowerCap   |===================             |
    3152.008     1252     997.5       47    SwPowerCap   |====================            |
    3202.992     1252     997.5       47    SwPowerCap   |====================            |
    3253.647     1170     997.2       48    SwPowerCap   |===================             |
    3304.646     1170     997.2       48    SwPowerCap   |===================             |
    3355.332     1260     995.1       47    SwPowerCap   |=====================           |
    3406.261     1260     995.1       47    SwPowerCap   |=====================           |
    3456.933     1222     993.1       48    SwPowerCap   |====================            |
    3507.763     1222     993.1       48    SwPowerCap   |====================            |
    3558.410     1215     990.3       48    SwPowerCap   |====================            |
    3609.355     1215     990.3       48    SwPowerCap   |====================            |
    3685.579     1192     989.8       48    SwPowerCap   |===================             |
    3736.506     1192     989.8       48    SwPowerCap   |===================             |
    3787.563     1245     989.0       48    SwPowerCap   |====================            |
    3838.478     1245     989.0       48    SwPowerCap   |====================            |
    3889.485     1192     989.4       48    SwPowerCap   |===================             |
    3940.366     1192     989.4       48    SwPowerCap   |===================             |
    3991.363     1192     987.6       48    SwPowerCap   |===================             |
    4042.178     1192     987.6       48    SwPowerCap   |===================             |
    4093.097     1245     984.7       48    SwPowerCap   |====================            |
    4143.964     1237     984.7       48    SwPowerCap   |====================            |
    4194.888     1237     981.9       48    SwPowerCap   |====================            |
    4245.785     1215     982.2       48    SwPowerCap   |====================            |
    4297.723     1215     982.2       48    SwPowerCap   |====================            |
    4348.579     1215     983.0       48    SwPowerCap   |====================            |
    4399.454     1215     983.0       48    SwPowerCap   |====================            |
    4450.281     1192     983.2       48    SwPowerCap   |===================             |
    4501.108     1192     983.2       48    SwPowerCap   |===================             |
    4551.916     1215     982.5       48    SwPowerCap   |====================            |
    4602.925     1215     982.5       48    SwPowerCap   |====================            |
    4653.728     1177     982.6       48    SwPowerCap   |===================             |
    4704.716     1177     982.6       48    SwPowerCap   |===================             |
    4767.770     1245     984.2       48    SwPowerCap   |====================            |
    4818.911     1245     984.2       48    SwPowerCap   |====================            |
    4873.766     1230     982.0       48    SwPowerCap   |====================            |
    4930.742     1230     982.0       48    SwPowerCap   |====================            |
    4981.633     1192     982.3       48    SwPowerCap   |===================             |
    5032.442     1192     982.3       48    SwPowerCap   |===================             |
    5083.390     1192     983.3       48    SwPowerCap   |===================             |
    5135.229     1192     983.3       48    SwPowerCap   |===================             |
    5186.092     1170     984.3       48    SwPowerCap   |===================             |
    5236.978     1170     984.3       48    SwPowerCap   |===================             |
    5287.832     1185     983.3       48    SwPowerCap   |===================             |
    5338.731     1185     983.3       48    SwPowerCap   |===================             |
    5389.523     1192     985.3       48    SwPowerCap   |===================             |
    5440.389     1192     985.3       48    SwPowerCap   |===================             |
    5492.786     1230     987.5       48    SwPowerCap   |====================            |
Average Runtime: 6672.33 us
Average Throughput: 1318.29 TFLOP/s
```

</details>

### 32768x32768x32768

<details>
<summary>10 runs</summary>

```
Shape: 32768 * 32768 * 32768
Die SMs: 70 / 78, task rows: 61 / 67
Allocated device memory
Initialized device memory
Window: 4668.492 ms (91 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4568 J (avg 978.6 W over window)
SM Clock: avg 1117.4 MHz sd 142.5 MHz min 1012 MHz max 1965 MHz
Power: avg 900.8 W min 244.164 W max 1006.8 W
Temp: avg 45.6 C min 34 C max 47 C
Throttle: SwPowerCap

Trace (91 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.107     1965     244.2       34          none   |================================|
      51.794     1965     244.2       34          none   |================================|
     102.601     1402     305.9       41          none   |=======================         |
     153.654     1402     305.9       41          none   |=======================         |
     204.503     1117     382.2       41    SwPowerCap   |==================              |
     255.361     1117     382.2       41    SwPowerCap   |==================              |
     306.268     1222     465.0       43    SwPowerCap   |====================            |
     358.029     1222     465.0       43    SwPowerCap   |====================            |
     414.917     1087     544.8       44    SwPowerCap   |==================              |
     467.605     1087     544.8       44    SwPowerCap   |==================              |
     518.374     1095     612.5       45    SwPowerCap   |==================              |
     568.960     1095     612.5       45    SwPowerCap   |==================              |
     620.719     1050     692.8       45    SwPowerCap   |=================               |
     671.421     1050     692.8       45    SwPowerCap   |=================               |
     722.333     1087     766.3       45    SwPowerCap   |==================              |
     773.002     1087     766.3       45    SwPowerCap   |==================              |
     823.945     1177     838.4       45    SwPowerCap   |===================             |
     874.667     1177     838.4       45    SwPowerCap   |===================             |
     925.491     1117     914.2       45    SwPowerCap   |==================              |
     976.144     1117     914.2       45    SwPowerCap   |==================              |
    1026.993     1132     987.6       46    SwPowerCap   |==================              |
    1077.694     1170     987.6       46    SwPowerCap   |===================             |
    1128.555     1170    1006.8       46    SwPowerCap   |===================             |
    1183.690     1065    1002.4       46    SwPowerCap   |=================               |
    1234.554     1065    1002.4       46    SwPowerCap   |=================               |
    1286.493     1117     998.5       46    SwPowerCap   |==================              |
    1337.310     1117     998.5       46    SwPowerCap   |==================              |
    1388.133     1132     995.8       45    SwPowerCap   |==================              |
    1438.960     1132     995.8       45    SwPowerCap   |==================              |
    1489.778     1132     989.0       46    SwPowerCap   |==================              |
    1540.744     1132     989.0       46    SwPowerCap   |==================              |
    1592.706     1012     990.8       46    SwPowerCap   |================                |
    1643.327     1012     990.8       46    SwPowerCap   |================                |
    1694.168     1050     991.4       46    SwPowerCap   |=================               |
    1745.048     1050     991.4       46    SwPowerCap   |=================               |
    1795.849     1072     996.7       47    SwPowerCap   |=================               |
    1846.119     1072     996.7       47    SwPowerCap   |=================               |
    1896.908     1095     993.9       46    SwPowerCap   |==================              |
    1947.810     1095     993.9       46    SwPowerCap   |==================              |
    1998.552     1140     994.7       46    SwPowerCap   |===================             |
    2049.538     1140     994.7       46    SwPowerCap   |===================             |
    2102.298     1035     990.6       46    SwPowerCap   |=================               |
    2153.115     1035     990.6       46    SwPowerCap   |=================               |
    2205.964     1125     991.6       46    SwPowerCap   |==================              |
    2256.666     1125     991.6       46    SwPowerCap   |==================              |
    2307.520     1057     990.8       46    SwPowerCap   |=================               |
    2359.346     1057     990.8       46    SwPowerCap   |=================               |
    2410.108     1065     988.8       46    SwPowerCap   |=================               |
    2460.882     1065     988.8       46    SwPowerCap   |=================               |
    2511.660     1117     989.6       46    SwPowerCap   |==================              |
    2562.419     1117     989.6       46    SwPowerCap   |==================              |
    2614.274     1050     989.5       47    SwPowerCap   |=================               |
    2665.140     1050     989.5       47    SwPowerCap   |=================               |
    2715.890     1050     989.2       46    SwPowerCap   |=================               |
    2766.649     1050     989.2       46    SwPowerCap   |=================               |
    2817.303     1072     985.9       47    SwPowerCap   |=================               |
    2869.080     1072     985.9       47    SwPowerCap   |=================               |
    2919.856     1155     987.9       47    SwPowerCap   |===================             |
    2970.671     1155     987.9       47    SwPowerCap   |===================             |
    3021.498     1072     987.5       47    SwPowerCap   |=================               |
    3072.183     1072     987.5       47    SwPowerCap   |=================               |
    3122.982     1102     991.2       46    SwPowerCap   |==================              |
    3178.882     1012     991.2       46    SwPowerCap   |================                |
    3229.807     1012     992.6       47    SwPowerCap   |================                |
    3281.559     1095     991.0       47    SwPowerCap   |==================              |
    3331.939     1095     991.0       47    SwPowerCap   |==================              |
    3382.658     1185     993.2       47    SwPowerCap   |===================             |
    3433.620     1185     993.2       47    SwPowerCap   |===================             |
    3484.357     1072     992.2       47    SwPowerCap   |=================               |
    3535.470     1072     992.2       47    SwPowerCap   |=================               |
    3586.264     1050     990.9       46    SwPowerCap   |=================               |
    3636.518     1050     990.9       46    SwPowerCap   |=================               |
    3686.767     1050     992.5       46    SwPowerCap   |=================               |
    3737.848     1050     992.5       46    SwPowerCap   |=================               |
    3788.699     1117     993.5       47    SwPowerCap   |==================              |
    3845.798     1117     993.5       47    SwPowerCap   |==================              |
    3897.288     1012     992.4       47    SwPowerCap   |================                |
    3948.109     1012     992.4       47    SwPowerCap   |================                |
    3999.015     1057     992.6       47    SwPowerCap   |=================               |
    4050.388     1057     992.6       47    SwPowerCap   |=================               |
    4100.980     1057     994.0       47    SwPowerCap   |=================               |
    4151.839     1057     994.0       47    SwPowerCap   |=================               |
    4203.435     1072     990.9       46    SwPowerCap   |=================               |
    4254.073     1072     990.9       46    SwPowerCap   |=================               |
    4304.692     1125     993.0       47    SwPowerCap   |==================              |
    4355.610     1125     993.0       47    SwPowerCap   |==================              |
    4407.572     1072     990.6       47    SwPowerCap   |=================               |
    4460.538     1072     990.6       47    SwPowerCap   |=================               |
    4511.509     1110     993.6       47    SwPowerCap   |==================              |
    4562.754     1110     993.6       47    SwPowerCap   |==================              |
    4615.745     1072     994.7       47    SwPowerCap   |=================               |
Average Runtime: 55943.5 us
Average Throughput: 1257.85 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 76 / 72, task rows: 66 / 62
Allocated device memory
Initialized device memory
Window: 4626.093 ms (91 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4564 J (avg 986.6 W over window)
SM Clock: avg 1090.4 MHz sd 163.8 MHz min 945 MHz max 1965 MHz
Power: avg 908.7 W min 253.577 W max 1014.05 W
Temp: avg 50.3 C min 37 C max 52 C
Throttle: SwPowerCap

Trace (91 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.285     1965     253.6       37          none   |================================|
      52.650     1965     296.0       37          none   |================================|
     103.340     1965     296.0       37          none   |================================|
     154.403     1057     382.5       46    SwPowerCap   |=================               |
     205.140     1057     382.5       46    SwPowerCap   |=================               |
     256.352     1102     457.9       46    SwPowerCap   |==================              |
     307.096     1102     457.9       46    SwPowerCap   |==================              |
     357.937     1110     538.8       48    SwPowerCap   |==================              |
     408.146     1110     538.8       48    SwPowerCap   |==================              |
     459.005     1110     619.9       49    SwPowerCap   |==================              |
     509.695     1110     619.9       49    SwPowerCap   |==================              |
     560.505      945     688.9       49    SwPowerCap   |===============                 |
     611.175      945     688.9       49    SwPowerCap   |===============                 |
     662.136     1042     749.1       48    SwPowerCap   |=================               |
     712.829     1042     749.1       48    SwPowerCap   |=================               |
     763.759     1042     829.5       49    SwPowerCap   |=================               |
     814.406     1042     829.5       49    SwPowerCap   |=================               |
     865.372     1080     902.8       49    SwPowerCap   |==================              |
     916.050     1080     902.8       49    SwPowerCap   |==================              |
     967.010     1057     964.6       50    SwPowerCap   |=================               |
    1017.656     1057     964.6       50    SwPowerCap   |=================               |
    1068.626     1087    1014.1       50    SwPowerCap   |==================              |
    1119.271     1087    1014.1       50    SwPowerCap   |==================              |
    1170.203     1072    1002.8       51    SwPowerCap   |=================               |
    1220.863     1072    1002.8       51    SwPowerCap   |=================               |
    1271.940     1072     999.3       50    SwPowerCap   |=================               |
    1322.558     1072     999.3       50    SwPowerCap   |=================               |
    1373.334     1087     992.9       51    SwPowerCap   |==================              |
    1423.972     1087     992.9       51    SwPowerCap   |==================              |
    1474.824     1057     986.7       51    SwPowerCap   |=================               |
    1525.477     1057     986.7       51    SwPowerCap   |=================               |
    1576.290     1050     988.3       51    SwPowerCap   |=================               |
    1626.974     1050     988.3       51    SwPowerCap   |=================               |
    1677.823     1080     995.2       51    SwPowerCap   |==================              |
    1728.501     1080     995.2       51    SwPowerCap   |==================              |
    1779.411     1072     998.8       51    SwPowerCap   |=================               |
    1830.062     1072     998.8       51    SwPowerCap   |=================               |
    1880.967     1095     999.2       51    SwPowerCap   |==================              |
    1931.561     1095     999.2       51    SwPowerCap   |==================              |
    1982.468     1050     997.4       51    SwPowerCap   |=================               |
    2033.112     1050     997.4       51    SwPowerCap   |=================               |
    2084.087     1042     995.0       51    SwPowerCap   |=================               |
    2134.725     1042     995.0       51    SwPowerCap   |=================               |
    2185.661     1050     993.7       51    SwPowerCap   |=================               |
    2236.373     1050     993.7       51    SwPowerCap   |=================               |
    2287.228     1072     992.9       51    SwPowerCap   |=================               |
    2337.890     1072     992.9       51    SwPowerCap   |=================               |
    2388.662     1072     994.3       51    SwPowerCap   |=================               |
    2439.356     1072     994.3       51    SwPowerCap   |=================               |
    2490.059     1035     993.5       51    SwPowerCap   |=================               |
    2540.835     1035     993.5       51    SwPowerCap   |=================               |
    2591.536     1072     994.0       51    SwPowerCap   |=================               |
    2642.324     1072     994.0       51    SwPowerCap   |=================               |
    2693.047     1072     992.8       51    SwPowerCap   |=================               |
    2744.056     1080     992.8       51    SwPowerCap   |==================              |
    2794.858     1080     990.5       52    SwPowerCap   |==================              |
    2845.633     1087     992.7       52    SwPowerCap   |==================              |
    2896.423     1087     992.7       52    SwPowerCap   |==================              |
    2947.198     1020     991.8       51    SwPowerCap   |=================               |
    2997.973     1020     991.8       51    SwPowerCap   |=================               |
    3048.710     1072     990.6       51    SwPowerCap   |=================               |
    3099.460     1072     990.6       51    SwPowerCap   |=================               |
    3150.261     1065     991.8       52    SwPowerCap   |=================               |
    3201.050     1065     991.8       52    SwPowerCap   |=================               |
    3251.929     1065     994.1       52    SwPowerCap   |=================               |
    3302.716     1065     994.1       52    SwPowerCap   |=================               |
    3353.343     1057     994.5       52    SwPowerCap   |=================               |
    3404.134     1057     994.5       52    SwPowerCap   |=================               |
    3454.866     1012     993.5       51    SwPowerCap   |================                |
    3505.573     1012     993.5       51    SwPowerCap   |================                |
    3556.394     1065     991.7       52    SwPowerCap   |=================               |
    3607.033     1065     991.7       52    SwPowerCap   |=================               |
    3657.883     1072     992.4       52    SwPowerCap   |=================               |
    3708.539     1072     992.4       52    SwPowerCap   |=================               |
    3759.388     1027     991.1       52    SwPowerCap   |=================               |
    3810.036     1027     991.1       52    SwPowerCap   |=================               |
    3860.970     1042     989.8       52    SwPowerCap   |=================               |
    3911.679     1042     989.8       52    SwPowerCap   |=================               |
    3962.710     1050     990.0       52    SwPowerCap   |=================               |
    4013.749     1050     990.0       52    SwPowerCap   |=================               |
    4064.696     1080     993.8       52    SwPowerCap   |==================              |
    4115.657     1080     993.8       52    SwPowerCap   |==================              |
    4166.730     1057     994.1       52    SwPowerCap   |=================               |
    4217.496     1057     994.1       52    SwPowerCap   |=================               |
    4268.645     1050     992.1       52    SwPowerCap   |=================               |
    4319.532     1050     992.1       52    SwPowerCap   |=================               |
    4370.551     1050     990.6       52    SwPowerCap   |=================               |
    4421.443     1050     990.6       52    SwPowerCap   |=================               |
    4471.950     1042     991.5       52    SwPowerCap   |=================               |
    4523.505     1042     991.5       52    SwPowerCap   |=================               |
    4574.520     1057     992.9       52    SwPowerCap   |=================               |
Average Runtime: 55995.3 us
Average Throughput: 1256.69 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 74 / 74, task rows: 64 / 64
Allocated device memory
Initialized device memory
Window: 4542.077 ms (89 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4515 J (avg 994.2 W over window)
SM Clock: avg 1141.5 MHz sd 161.1 MHz min 1042 MHz max 1965 MHz
Power: avg 903.1 W min 255.154 W max 1008.98 W
Temp: avg 46.7 C min 34 C max 48 C
Throttle: SwPowerCap

Trace (89 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.139     1965     255.2       34          none   |================================|
      51.980     1965     265.6       34          none   |================================|
     102.952     1965     265.6       34          none   |================================|
     153.752     1237     354.3       43    SwPowerCap   |====================            |
     204.731     1237     354.3       43    SwPowerCap   |====================            |
     255.623     1237     435.3       44    SwPowerCap   |====================            |
     306.608     1237     435.3       44    SwPowerCap   |====================            |
     357.516     1170     508.7       45    SwPowerCap   |===================             |
     408.459     1170     508.7       45    SwPowerCap   |===================             |
     459.404     1245     587.9       46    SwPowerCap   |====================            |
     510.317     1245     587.9       46    SwPowerCap   |====================            |
     561.257     1042     663.2       45    SwPowerCap   |=================               |
     612.104     1042     663.2       45    SwPowerCap   |=================               |
     663.058     1110     733.4       46    SwPowerCap   |==================              |
     718.055     1110     733.4       46    SwPowerCap   |==================              |
     773.063     1110     795.6       46    SwPowerCap   |==================              |
     823.975     1185     879.4       46    SwPowerCap   |===================             |
     874.937     1185     879.4       46    SwPowerCap   |===================             |
     925.817     1117     952.3       47    SwPowerCap   |==================              |
     976.735     1117     952.3       47    SwPowerCap   |==================              |
    1027.579     1072    1009.0       47    SwPowerCap   |=================               |
    1078.482     1072    1009.0       47    SwPowerCap   |=================               |
    1129.271     1065    1005.3       47    SwPowerCap   |=================               |
    1180.203     1065    1005.3       47    SwPowerCap   |=================               |
    1230.987     1057    1000.8       47    SwPowerCap   |=================               |
    1281.962     1057    1000.8       47    SwPowerCap   |=================               |
    1332.710     1087     997.9       47    SwPowerCap   |==================              |
    1382.757     1087     997.9       47    SwPowerCap   |==================              |
    1434.555     1057     993.2       47    SwPowerCap   |=================               |
    1485.622     1057     993.2       47    SwPowerCap   |=================               |
    1536.430     1057     990.2       47    SwPowerCap   |=================               |
    1587.412     1057     990.2       47    SwPowerCap   |=================               |
    1638.284     1110     993.9       47    SwPowerCap   |==================              |
    1691.351     1110     993.9       47    SwPowerCap   |==================              |
    1742.122     1177     994.8       48    SwPowerCap   |===================             |
    1795.189     1177     994.8       48    SwPowerCap   |===================             |
    1845.874     1095     995.0       47    SwPowerCap   |==================              |
    1896.833     1095     995.0       47    SwPowerCap   |==================              |
    1947.555     1147     994.8       47    SwPowerCap   |===================             |
    1998.505     1147     994.8       47    SwPowerCap   |===================             |
    2049.205     1087     993.7       47    SwPowerCap   |==================              |
    2100.196     1087     993.7       47    SwPowerCap   |==================              |
    2150.918     1117     993.3       48    SwPowerCap   |==================              |
    2201.712     1117     993.3       48    SwPowerCap   |==================              |
    2252.475     1095     992.4       47    SwPowerCap   |==================              |
    2303.344     1095     992.4       47    SwPowerCap   |==================              |
    2354.115     1110     991.3       47    SwPowerCap   |==================              |
    2404.979     1110     991.3       47    SwPowerCap   |==================              |
    2455.829     1125     991.5       48    SwPowerCap   |==================              |
    2506.627     1125     991.5       48    SwPowerCap   |==================              |
    2557.480     1170     992.8       48    SwPowerCap   |===================             |
    2608.198     1170     992.8       48    SwPowerCap   |===================             |
    2659.201     1065     991.0       47    SwPowerCap   |=================               |
    2710.019     1065     991.0       47    SwPowerCap   |=================               |
    2760.852     1102     990.9       48    SwPowerCap   |==================              |
    2811.730     1102     990.9       48    SwPowerCap   |==================              |
    2862.556     1057     990.2       48    SwPowerCap   |=================               |
    2913.392     1057     990.2       48    SwPowerCap   |=================               |
    2964.189     1065     991.2       48    SwPowerCap   |=================               |
    3015.052     1065     991.2       48    SwPowerCap   |=================               |
    3065.880     1072     993.4       48    SwPowerCap   |=================               |
    3116.776     1072     993.4       48    SwPowerCap   |=================               |
    3167.501     1147     993.8       48    SwPowerCap   |===================             |
    3218.430     1147     993.8       48    SwPowerCap   |===================             |
    3269.265     1102     994.4       47    SwPowerCap   |==================              |
    3320.144     1102     994.4       47    SwPowerCap   |==================              |
    3371.001     1102     993.7       48    SwPowerCap   |==================              |
    3421.902     1087     993.4       48    SwPowerCap   |==================              |
    3472.780     1087     993.4       48    SwPowerCap   |==================              |
    3523.578     1065     991.2       48    SwPowerCap   |=================               |
    3574.508     1065     991.2       48    SwPowerCap   |=================               |
    3625.393     1087     993.6       48    SwPowerCap   |==================              |
    3676.291     1087     993.6       48    SwPowerCap   |==================              |
    3727.157     1110     993.5       48    SwPowerCap   |==================              |
    3778.050     1110     993.5       48    SwPowerCap   |==================              |
    3829.935     1095     993.6       48    SwPowerCap   |==================              |
    3880.778     1095     993.6       48    SwPowerCap   |==================              |
    3931.662     1102     992.4       48    SwPowerCap   |==================              |
    3982.462     1102     992.4       48    SwPowerCap   |==================              |
    4033.195     1102     991.0       48    SwPowerCap   |==================              |
    4083.956     1102     991.0       48    SwPowerCap   |==================              |
    4134.816     1102     990.3       48    SwPowerCap   |==================              |
    4185.504     1102     990.3       48    SwPowerCap   |==================              |
    4236.319     1140     990.3       48    SwPowerCap   |===================             |
    4287.114     1140     990.3       48    SwPowerCap   |===================             |
    4337.985     1140     991.0       48    SwPowerCap   |===================             |
    4388.828     1140     991.0       48    SwPowerCap   |===================             |
    4439.651     1132     991.0       48    SwPowerCap   |==================              |
    4490.482     1132     991.0       48    SwPowerCap   |==================              |
Average Runtime: 54491.4 us
Average Throughput: 1291.37 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 76 / 72, task rows: 66 / 62
Allocated device memory
Initialized device memory
Window: 4349.261 ms (86 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4326 J (avg 994.8 W over window)
SM Clock: avg 1235.7 MHz sd 144.6 MHz min 1110 MHz max 1965 MHz
Power: avg 902.2 W min 257.172 W max 1011.44 W
Temp: avg 55.6 C min 43 C max 57 C
Throttle: SwPowerCap

Trace (86 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.238     1965     257.2       43          none   |================================|
      51.645     1965     301.9       46          none   |================================|
     102.051     1965     301.9       46          none   |================================|
     152.395     1170     383.2       51    SwPowerCap   |===================             |
     203.361     1170     383.2       51    SwPowerCap   |===================             |
     253.751     1207     462.1       52    SwPowerCap   |====================            |
     304.171     1207     462.1       52    SwPowerCap   |====================            |
     354.569     1282     541.6       54    SwPowerCap   |=====================           |
     405.221     1282     541.6       54    SwPowerCap   |=====================           |
     455.320     1170     616.2       55    SwPowerCap   |===================             |
     505.964     1170     616.2       55    SwPowerCap   |===================             |
     556.376     1155     677.3       54    SwPowerCap   |===================             |
     606.460     1155     677.3       54    SwPowerCap   |===================             |
     656.949     1110     757.4       54    SwPowerCap   |==================              |
     707.415     1110     757.4       54    SwPowerCap   |==================              |
     758.536     1200     818.5       55    SwPowerCap   |====================            |
     809.352     1200     818.5       55    SwPowerCap   |====================            |
     859.447     1207     899.3       54    SwPowerCap   |====================            |
     909.891     1207     899.3       54    SwPowerCap   |====================            |
     960.336     1162     964.3       56    SwPowerCap   |===================             |
    1010.483     1162     964.3       56    SwPowerCap   |===================             |
    1060.903     1215    1011.4       55    SwPowerCap   |====================            |
    1111.318     1215    1011.4       55    SwPowerCap   |====================            |
    1161.813     1140    1002.6       56    SwPowerCap   |===================             |
    1212.612     1140    1002.6       56    SwPowerCap   |===================             |
    1262.912     1162     991.9       55    SwPowerCap   |===================             |
    1313.079     1162     991.9       55    SwPowerCap   |===================             |
    1364.077     1267     991.9       56    SwPowerCap   |=====================           |
    1414.858     1267     991.9       56    SwPowerCap   |=====================           |
    1465.337     1215     985.8       56    SwPowerCap   |====================            |
    1515.748     1215     985.8       56    SwPowerCap   |====================            |
    1566.412     1252     989.2       56    SwPowerCap   |====================            |
    1617.470     1252     989.2       56    SwPowerCap   |====================            |
    1667.923     1260     992.2       56    SwPowerCap   |=====================           |
    1718.465     1260     992.2       56    SwPowerCap   |=====================           |
    1768.860     1140     987.3       56    SwPowerCap   |===================             |
    1819.703     1140     987.3       56    SwPowerCap   |===================             |
    1870.749     1215     992.6       56    SwPowerCap   |====================            |
    1921.783     1215     992.6       56    SwPowerCap   |====================            |
    1972.613     1192     990.8       56    SwPowerCap   |===================             |
    2022.894     1192     990.8       56    SwPowerCap   |===================             |
    2073.313     1230     991.5       56    SwPowerCap   |====================            |
    2124.373     1230     991.5       56    SwPowerCap   |====================            |
    2174.700     1245     989.4       56    SwPowerCap   |====================            |
    2225.722     1245     989.4       56    SwPowerCap   |====================            |
    2276.224     1245     998.9       57    SwPowerCap   |====================            |
    2326.762     1245     998.9       57    SwPowerCap   |====================            |
    2377.399     1230     995.9       57    SwPowerCap   |====================            |
    2427.542     1230     995.9       57    SwPowerCap   |====================            |
    2477.931     1215     992.6       57    SwPowerCap   |====================            |
    2528.181     1215     992.6       57    SwPowerCap   |====================            |
    2578.522     1185     991.8       57    SwPowerCap   |===================             |
    2629.419     1185     991.8       57    SwPowerCap   |===================             |
    2679.723     1252     991.7       57    SwPowerCap   |====================            |
    2730.813     1252     991.7       57    SwPowerCap   |====================            |
    2780.929     1252     992.2       57    SwPowerCap   |====================            |
    2831.585     1252     992.2       57    SwPowerCap   |====================            |
    2882.939     1237     992.9       57    SwPowerCap   |====================            |
    2933.350     1237     992.9       57    SwPowerCap   |====================            |
    2983.730     1140     994.2       57    SwPowerCap   |===================             |
    3034.466     1140     994.2       57    SwPowerCap   |===================             |
    3084.824     1230     992.7       57    SwPowerCap   |====================            |
    3135.665     1230     992.7       57    SwPowerCap   |====================            |
    3185.874     1207     993.8       57    SwPowerCap   |====================            |
    3236.451     1207     993.8       57    SwPowerCap   |====================            |
    3286.938     1222     989.8       57    SwPowerCap   |====================            |
    3337.157     1222     989.8       57    SwPowerCap   |====================            |
    3388.266     1162     988.2       57    SwPowerCap   |===================             |
    3438.657     1162     988.2       57    SwPowerCap   |===================             |
    3489.764     1215     989.8       57    SwPowerCap   |====================            |
    3540.584     1215     989.8       57    SwPowerCap   |====================            |
    3591.235     1245     990.1       57    SwPowerCap   |====================            |
    3641.825     1245     990.1       57    SwPowerCap   |====================            |
    3692.277     1222     990.4       57    SwPowerCap   |====================            |
    3742.706     1222     990.4       57    SwPowerCap   |====================            |
    3793.490     1215     990.3       57    SwPowerCap   |====================            |
    3843.944     1215     990.3       57    SwPowerCap   |====================            |
    3894.644     1230     990.8       57    SwPowerCap   |====================            |
    3944.967     1230     990.8       57    SwPowerCap   |====================            |
    3996.359     1252     986.8       57    SwPowerCap   |====================            |
    4046.672     1252     986.8       57    SwPowerCap   |====================            |
    4097.168     1140     991.0       57    SwPowerCap   |===================             |
    4147.298     1140     991.0       57    SwPowerCap   |===================             |
    4197.664     1260     988.6       57    SwPowerCap   |=====================           |
    4248.266     1260     988.6       57    SwPowerCap   |=====================           |
    4298.536     1267     987.9       57    SwPowerCap   |=====================           |
Average Runtime: 52367.7 us
Average Throughput: 1343.74 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 74 / 74, task rows: 64 / 64
Allocated device memory
Initialized device memory
Window: 4754.761 ms (93 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4670 J (avg 982.3 W over window)
SM Clock: avg 1062.4 MHz sd 149.2 MHz min 967 MHz max 1965 MHz
Power: avg 905.3 W min 262.383 W max 1004.95 W
Temp: avg 47.5 C min 35 C max 49 C
Throttle: SwPowerCap

Trace (93 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.137     1965     262.4       35          none   |================================|
      53.995     1965     262.4       35          none   |================================|
     104.986     1440     315.6       42          none   |=======================         |
     156.059     1440     315.6       42          none   |=======================         |
     206.824     1042     389.7       43    SwPowerCap   |=================               |
     257.752     1042     389.7       43    SwPowerCap   |=================               |
     308.556     1065     467.4       44    SwPowerCap   |=================               |
     359.382     1065     467.4       44    SwPowerCap   |=================               |
     410.255     1095     544.0       46    SwPowerCap   |==================              |
     461.166     1095     544.0       46    SwPowerCap   |==================              |
     512.100     1057     636.3       46    SwPowerCap   |=================               |
     563.047     1057     636.3       46    SwPowerCap   |=================               |
     613.913     1005     698.3       46    SwPowerCap   |================                |
     665.887     1005     698.3       46    SwPowerCap   |================                |
     716.728     1035     755.1       47    SwPowerCap   |=================               |
     767.714     1035     755.1       47    SwPowerCap   |=================               |
     818.638     1035     841.2       47    SwPowerCap   |=================               |
     869.568     1035     841.2       47    SwPowerCap   |=================               |
     920.523     1042     911.2       47    SwPowerCap   |=================               |
     971.451     1042     911.2       47    SwPowerCap   |=================               |
    1022.328     1027     984.3       47    SwPowerCap   |=================               |
    1073.241     1027     984.3       47    SwPowerCap   |=================               |
    1123.301     1027    1004.9       47    SwPowerCap   |=================               |
    1174.179     1027    1004.9       47    SwPowerCap   |=================               |
    1225.152     1050    1000.9       48    SwPowerCap   |=================               |
    1275.990     1050    1000.9       48    SwPowerCap   |=================               |
    1326.911     1027    1000.6       48    SwPowerCap   |=================               |
    1377.741     1042    1000.6       48    SwPowerCap   |=================               |
    1428.670     1042     997.4       48    SwPowerCap   |=================               |
    1479.550     1027     990.0       48    SwPowerCap   |=================               |
    1530.522     1027     990.0       48    SwPowerCap   |=================               |
    1581.431     1042     992.2       47    SwPowerCap   |=================               |
    1632.328     1042     992.2       47    SwPowerCap   |=================               |
    1688.252      982     991.9       48    SwPowerCap   |================                |
    1739.026      982     991.9       48    SwPowerCap   |================                |
    1789.888     1117     995.0       48    SwPowerCap   |==================              |
    1840.738     1117     995.0       48    SwPowerCap   |==================              |
    1891.582     1020     997.7       48    SwPowerCap   |=================               |
    1942.488     1020     997.7       48    SwPowerCap   |=================               |
    1993.304      967     996.4       48    SwPowerCap   |================                |
    2044.208      967     996.4       48    SwPowerCap   |================                |
    2095.051     1057     995.9       48    SwPowerCap   |=================               |
    2145.978     1057     995.9       48    SwPowerCap   |=================               |
    2196.744     1012     995.9       48    SwPowerCap   |================                |
    2247.590     1012     995.9       48    SwPowerCap   |================                |
    2298.332     1050     993.7       48    SwPowerCap   |=================               |
    2349.231     1050     993.7       48    SwPowerCap   |=================               |
    2400.077     1057     995.3       48    SwPowerCap   |=================               |
    2450.972     1057     995.3       48    SwPowerCap   |=================               |
    2501.871     1050     994.7       49    SwPowerCap   |=================               |
    2552.759     1050     994.7       49    SwPowerCap   |=================               |
    2603.626      982     994.7       49    SwPowerCap   |================                |
    2657.627      982     994.7       49    SwPowerCap   |================                |
    2709.540      982     996.0       49    SwPowerCap   |================                |
    2760.414      982     996.0       49    SwPowerCap   |================                |
    2811.317     1005     992.8       48    SwPowerCap   |================                |
    2862.234     1005     992.8       48    SwPowerCap   |================                |
    2913.052     1027     990.3       49    SwPowerCap   |=================               |
    2964.007     1027     990.3       49    SwPowerCap   |=================               |
    3014.836     1027     991.2       49    SwPowerCap   |=================               |
    3065.859     1027     991.2       49    SwPowerCap   |=================               |
    3116.791     1035     991.3       48    SwPowerCap   |=================               |
    3167.794     1035     991.3       48    SwPowerCap   |=================               |
    3218.607     1012     991.4       48    SwPowerCap   |================                |
    3272.494     1012     991.4       48    SwPowerCap   |================                |
    3323.263     1095     991.6       49    SwPowerCap   |==================              |
    3374.242     1095     991.6       49    SwPowerCap   |==================              |
    3424.987     1035     990.4       49    SwPowerCap   |=================               |
    3475.968     1035     990.4       49    SwPowerCap   |=================               |
    3526.729     1035     991.8       49    SwPowerCap   |=================               |
    3577.778     1035     991.8       49    SwPowerCap   |=================               |
    3629.552     1042     992.6       48    SwPowerCap   |=================               |
    3681.536     1065     991.7       48    SwPowerCap   |=================               |
    3732.321     1065     991.7       49    SwPowerCap   |=================               |
    3783.268     1050     991.4       49    SwPowerCap   |=================               |
    3834.016     1050     991.4       49    SwPowerCap   |=================               |
    3884.916     1057     994.2       49    SwPowerCap   |=================               |
    3935.693     1057     994.2       49    SwPowerCap   |=================               |
    3986.604     1042     994.1       49    SwPowerCap   |=================               |
    4037.465     1042     994.1       49    SwPowerCap   |=================               |
    4088.370     1050     993.6       49    SwPowerCap   |=================               |
    4139.416     1050     993.6       49    SwPowerCap   |=================               |
    4190.211     1020     993.6       49    SwPowerCap   |=================               |
    4241.110     1020     993.6       49    SwPowerCap   |=================               |
    4291.922      997     994.0       49    SwPowerCap   |================                |
    4342.797      997     994.0       49    SwPowerCap   |================                |
    4393.619     1035     993.6       49    SwPowerCap   |=================               |
    4444.477     1035     993.6       49    SwPowerCap   |=================               |
    4495.379     1027     994.1       49    SwPowerCap   |=================               |
    4546.251     1027     994.1       49    SwPowerCap   |=================               |
    4597.112      982     993.3       49    SwPowerCap   |================                |
    4653.005      982     993.3       49    SwPowerCap   |================                |
    4703.918      997     992.8       49    SwPowerCap   |================                |
Average Runtime: 57232.3 us
Average Throughput: 1229.53 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 74 / 74, task rows: 64 / 64
Allocated device memory
Initialized device memory
Window: 4626.884 ms (91 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4621 J (avg 998.9 W over window)
SM Clock: avg 1099.1 MHz sd 164.6 MHz min 1005 MHz max 1965 MHz
Power: avg 908.1 W min 263.706 W max 1020.46 W
Temp: avg 61.4 C min 49 C max 63 C
Throttle: SwPowerCap

Trace (91 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.084     1965     263.7       49          none   |================================|
      51.321     1965     305.4       49          none   |================================|
     102.169     1965     305.4       49          none   |================================|
     152.976     1155     396.7       59    SwPowerCap   |===================             |
     203.837     1155     396.7       59    SwPowerCap   |===================             |
     254.707     1005     466.7       58    SwPowerCap   |================                |
     305.549     1005     466.7       58    SwPowerCap   |================                |
     356.419     1087     541.6       59    SwPowerCap   |==================              |
     407.233     1087     541.6       59    SwPowerCap   |==================              |
     458.053     1140     603.5       60    SwPowerCap   |===================             |
     508.906     1140     603.5       60    SwPowerCap   |===================             |
     559.748     1020     686.3       61    SwPowerCap   |=================               |
     610.567     1020     686.3       61    SwPowerCap   |=================               |
     661.428     1080     760.4       60    SwPowerCap   |==================              |
     712.288     1080     760.4       60    SwPowerCap   |==================              |
     763.163     1080     817.5       61    SwPowerCap   |==================              |
     814.084     1080     817.5       61    SwPowerCap   |==================              |
     864.894     1080     905.7       61    SwPowerCap   |==================              |
     915.767     1080     905.7       61    SwPowerCap   |==================              |
     966.487     1087     978.6       62    SwPowerCap   |==================              |
    1017.368     1087     978.6       62    SwPowerCap   |==================              |
    1068.099     1050    1020.5       62    SwPowerCap   |=================               |
    1119.067     1050    1020.5       62    SwPowerCap   |=================               |
    1169.766     1117     999.9       61    SwPowerCap   |==================              |
    1220.756     1117     999.9       61    SwPowerCap   |==================              |
    1271.465     1072    1003.2       61    SwPowerCap   |=================               |
    1322.434     1072    1003.2       61    SwPowerCap   |=================               |
    1373.152     1035     994.9       61    SwPowerCap   |=================               |
    1424.124     1035     994.9       61    SwPowerCap   |=================               |
    1474.919     1087     991.1       62    SwPowerCap   |==================              |
    1525.923     1087     991.1       62    SwPowerCap   |==================              |
    1576.639     1065     993.5       62    SwPowerCap   |=================               |
    1627.602     1065     993.5       62    SwPowerCap   |=================               |
    1678.284     1050     994.4       62    SwPowerCap   |=================               |
    1729.285     1050     994.4       62    SwPowerCap   |=================               |
    1780.002     1080     993.0       62    SwPowerCap   |==================              |
    1830.996     1080     993.0       62    SwPowerCap   |==================              |
    1881.694     1012     993.3       62    SwPowerCap   |================                |
    1932.646     1012     993.3       62    SwPowerCap   |================                |
    1983.348     1020     991.3       62    SwPowerCap   |=================               |
    2034.228     1020     991.3       62    SwPowerCap   |=================               |
    2084.901     1072     989.5       62    SwPowerCap   |=================               |
    2135.838     1072     989.5       62    SwPowerCap   |=================               |
    2186.561     1005     986.8       62    SwPowerCap   |================                |
    2237.538     1005     986.8       62    SwPowerCap   |================                |
    2288.258     1035     985.3       61    SwPowerCap   |=================               |
    2339.310     1035     985.3       61    SwPowerCap   |=================               |
    2390.061     1057     987.6       62    SwPowerCap   |=================               |
    2440.975     1057     987.6       62    SwPowerCap   |=================               |
    2491.841     1110     990.0       62    SwPowerCap   |==================              |
    2542.725     1110     990.0       62    SwPowerCap   |==================              |
    2593.433     1095     989.9       63    SwPowerCap   |==================              |
    2644.370     1095     989.9       63    SwPowerCap   |==================              |
    2695.082     1087     990.1       62    SwPowerCap   |==================              |
    2746.110     1087     990.1       62    SwPowerCap   |==================              |
    2796.831     1057     990.7       63    SwPowerCap   |=================               |
    2847.834     1065     990.7       63    SwPowerCap   |=================               |
    2898.541     1065     989.1       63    SwPowerCap   |=================               |
    2949.445     1005     989.1       63    SwPowerCap   |================                |
    3000.161     1005     986.7       63    SwPowerCap   |================                |
    3051.035     1072     985.6       62    SwPowerCap   |=================               |
    3101.747     1072     985.6       62    SwPowerCap   |=================               |
    3152.717     1110     988.3       62    SwPowerCap   |==================              |
    3203.412     1110     988.3       62    SwPowerCap   |==================              |
    3254.406     1020     992.6       63    SwPowerCap   |=================               |
    3305.114     1020     992.6       63    SwPowerCap   |=================               |
    3356.048     1042     992.8       63    SwPowerCap   |=================               |
    3406.759     1042     992.8       63    SwPowerCap   |=================               |
    3457.654     1080     990.2       62    SwPowerCap   |==================              |
    3508.438     1080     990.2       62    SwPowerCap   |==================              |
    3559.288     1020     989.2       63    SwPowerCap   |=================               |
    3610.061     1020     989.2       63    SwPowerCap   |=================               |
    3660.921     1132     986.1       62    SwPowerCap   |==================              |
    3711.762     1132     986.1       62    SwPowerCap   |==================              |
    3762.641     1110     989.2       63    SwPowerCap   |==================              |
    3813.485     1110     989.2       63    SwPowerCap   |==================              |
    3864.277     1117     990.7       63    SwPowerCap   |==================              |
    3915.123     1117     990.7       63    SwPowerCap   |==================              |
    3965.922     1087     993.8       63    SwPowerCap   |==================              |
    4016.764     1087     993.8       63    SwPowerCap   |==================              |
    4067.543     1087     994.4       63    SwPowerCap   |==================              |
    4118.375     1087     994.4       63    SwPowerCap   |==================              |
    4169.176     1005     991.4       63    SwPowerCap   |================                |
    4220.042     1005     991.4       63    SwPowerCap   |================                |
    4270.907     1020     990.9       63    SwPowerCap   |=================               |
    4321.763     1020     990.9       63    SwPowerCap   |=================               |
    4372.627     1117     991.1       63    SwPowerCap   |==================              |
    4423.406     1117     991.1       63    SwPowerCap   |==================              |
    4474.279     1110     993.1       63    SwPowerCap   |==================              |
    4525.166     1110     993.1       63    SwPowerCap   |==================              |
    4576.054     1102     993.9       63    SwPowerCap   |==================              |
Average Runtime: 55744.4 us
Average Throughput: 1262.35 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 74 / 74, task rows: 64 / 64
Allocated device memory
Initialized device memory
Window: 4420.695 ms (87 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4424 J (avg 1000.9 W over window)
SM Clock: avg 1145.4 MHz sd 159.6 MHz min 1035 MHz max 1965 MHz
Power: avg 903.0 W min 263.709 W max 1018.87 W
Temp: avg 53.3 C min 40 C max 55 C
Throttle: SwPowerCap

Trace (87 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.173     1965     263.7       41          none   |================================|
      52.879     1965     282.8       40          none   |================================|
     103.674     1965     282.8       40          none   |================================|
     154.551     1057     378.9       51    SwPowerCap   |=================               |
     205.425     1057     378.9       51    SwPowerCap   |=================               |
     256.272     1200     449.8       50    SwPowerCap   |====================            |
     307.211     1200     449.8       50    SwPowerCap   |====================            |
     357.967     1192     527.6       51    SwPowerCap   |===================             |
     408.926     1192     527.6       51    SwPowerCap   |===================             |
     459.760     1102     605.0       53    SwPowerCap   |==================              |
     510.787     1102     605.0       53    SwPowerCap   |==================              |
     561.594     1035     668.6       53    SwPowerCap   |=================               |
     612.585     1035     668.6       53    SwPowerCap   |=================               |
     663.250     1042     747.0       52    SwPowerCap   |=================               |
     713.314     1042     747.0       52    SwPowerCap   |=================               |
     764.086     1117     815.3       53    SwPowerCap   |==================              |
     814.142     1117     815.3       53    SwPowerCap   |==================              |
     865.085     1072     875.1       53    SwPowerCap   |=================               |
     916.105     1072     875.1       53    SwPowerCap   |=================               |
     966.972     1110     961.8       53    SwPowerCap   |==================              |
    1017.997     1110     961.8       53    SwPowerCap   |==================              |
    1068.814     1110    1018.9       53    SwPowerCap   |==================              |
    1119.910     1102    1018.9       53    SwPowerCap   |==================              |
    1170.738     1102     997.7       53    SwPowerCap   |==================              |
    1221.809     1102     998.4       53    SwPowerCap   |==================              |
    1272.574     1102     998.4       53    SwPowerCap   |==================              |
    1323.637     1117     993.9       54    SwPowerCap   |==================              |
    1374.461     1117     993.9       54    SwPowerCap   |==================              |
    1424.534     1065     986.1       54    SwPowerCap   |=================               |
    1475.361     1065     986.1       54    SwPowerCap   |=================               |
    1525.550     1110     984.9       54    SwPowerCap   |==================              |
    1576.395     1110     984.9       54    SwPowerCap   |==================              |
    1626.566     1102     991.6       54    SwPowerCap   |==================              |
    1677.466     1102     991.6       54    SwPowerCap   |==================              |
    1727.645     1087     994.5       54    SwPowerCap   |==================              |
    1778.457     1087     994.5       54    SwPowerCap   |==================              |
    1829.524     1102     994.7       54    SwPowerCap   |==================              |
    1880.326     1102     994.7       54    SwPowerCap   |==================              |
    1931.327     1102     995.7       54    SwPowerCap   |==================              |
    1982.153     1102     995.7       54    SwPowerCap   |==================              |
    2032.255     1102     993.9       54    SwPowerCap   |==================              |
    2083.051     1102     993.9       54    SwPowerCap   |==================              |
    2133.116     1080     993.1       54    SwPowerCap   |==================              |
    2183.801     1080     993.1       54    SwPowerCap   |==================              |
    2234.754     1110     995.6       54    SwPowerCap   |==================              |
    2285.430     1110     995.6       54    SwPowerCap   |==================              |
    2336.333     1140     995.9       54    SwPowerCap   |===================             |
    2387.049     1140     995.9       54    SwPowerCap   |===================             |
    2438.039     1125     999.2       54    SwPowerCap   |==================              |
    2488.758     1125     999.2       54    SwPowerCap   |==================              |
    2539.853     1110     998.3       54    SwPowerCap   |==================              |
    2590.566     1110     998.3       54    SwPowerCap   |==================              |
    2641.656     1102     998.8       54    SwPowerCap   |==================              |
    2692.391     1102     998.8       54    SwPowerCap   |==================              |
    2743.483     1132     997.6       54    SwPowerCap   |==================              |
    2794.251     1132     997.6       54    SwPowerCap   |==================              |
    2845.340     1095     998.8       55    SwPowerCap   |==================              |
    2896.077     1095     998.8       55    SwPowerCap   |==================              |
    2947.010     1110     997.2       54    SwPowerCap   |==================              |
    2997.721     1110     997.2       54    SwPowerCap   |==================              |
    3048.753     1162     998.2       54    SwPowerCap   |===================             |
    3099.472     1162     998.2       54    SwPowerCap   |===================             |
    3150.409     1192     998.8       54    SwPowerCap   |===================             |
    3201.142     1192     998.8       54    SwPowerCap   |===================             |
    3251.976     1102     996.9       54    SwPowerCap   |==================              |
    3302.702     1102     996.9       54    SwPowerCap   |==================              |
    3353.666     1057     993.4       54    SwPowerCap   |=================               |
    3404.315     1057     993.4       54    SwPowerCap   |=================               |
    3455.199     1155     988.5       54    SwPowerCap   |===================             |
    3505.894     1155     988.5       54    SwPowerCap   |===================             |
    3556.888     1177     991.5       55    SwPowerCap   |===================             |
    3607.522     1177     991.5       55    SwPowerCap   |===================             |
    3658.563     1117     992.9       55    SwPowerCap   |==================              |
    3709.202     1117     992.9       55    SwPowerCap   |==================              |
    3760.179     1102     993.1       55    SwPowerCap   |==================              |
    3810.904     1102     993.1       55    SwPowerCap   |==================              |
    3861.002     1147     993.4       55    SwPowerCap   |===================             |
    3911.766     1147     993.4       55    SwPowerCap   |===================             |
    3962.692     1140     992.8       55    SwPowerCap   |===================             |
    4013.489     1140     992.8       55    SwPowerCap   |===================             |
    4064.369     1162     991.8       55    SwPowerCap   |===================             |
    4115.260     1162     991.8       55    SwPowerCap   |===================             |
    4166.262     1177     991.5       55    SwPowerCap   |===================             |
    4217.171     1177     991.5       55    SwPowerCap   |===================             |
    4268.088     1155     991.6       55    SwPowerCap   |===================             |
    4319.022     1155     991.6       55    SwPowerCap   |===================             |
    4369.901     1110     994.0       55    SwPowerCap   |==================              |
Average Runtime: 52513.5 us
Average Throughput: 1340.01 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 70 / 78, task rows: 61 / 67
Allocated device memory
Initialized device memory
Window: 4724.999 ms (92 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4677 J (avg 989.9 W over window)
SM Clock: avg 1079.0 MHz sd 135.0 MHz min 945 MHz max 1965 MHz
Power: avg 908.5 W min 261.411 W max 1010.43 W
Temp: avg 52.5 C min 42 C max 54 C
Throttle: SwPowerCap

Trace (92 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.227     1965     261.4       42          none   |================================|
      52.155     1965     261.4       42          none   |================================|
     102.658     1072     334.0       48          none   |=================               |
     153.208     1072     334.0       48          none   |=================               |
     204.107     1102     410.7       49    SwPowerCap   |==================              |
     254.930     1102     410.7       49    SwPowerCap   |==================              |
     305.364     1102     491.6       50    SwPowerCap   |==================              |
     355.854     1102     491.6       50    SwPowerCap   |==================              |
     406.062     1057     568.5       51    SwPowerCap   |=================               |
     456.617     1057     568.5       51    SwPowerCap   |=================               |
     507.053     1110     645.0       52    SwPowerCap   |==================              |
     557.426     1110     645.0       52    SwPowerCap   |==================              |
     607.852      945     715.4       51    SwPowerCap   |===============                 |
     658.226      945     715.4       51    SwPowerCap   |===============                 |
     708.878     1072     785.2       52    SwPowerCap   |=================               |
     759.494     1072     785.2       52    SwPowerCap   |=================               |
     820.153     1035     857.9       52    SwPowerCap   |=================               |
     871.114     1035     857.9       52    SwPowerCap   |=================               |
     923.417     1080     933.5       52    SwPowerCap   |==================              |
     975.555     1080     933.5       52    SwPowerCap   |==================              |
    1025.946     1110    1005.0       53    SwPowerCap   |==================              |
    1076.989     1110    1005.0       53    SwPowerCap   |==================              |
    1127.274     1042    1010.4       53    SwPowerCap   |=================               |
    1178.085     1042    1010.4       53    SwPowerCap   |=================               |
    1229.037     1072    1007.1       53    SwPowerCap   |=================               |
    1279.121     1072    1007.1       53    SwPowerCap   |=================               |
    1329.517     1050    1000.2       53    SwPowerCap   |=================               |
    1380.006     1050    1000.2       53    SwPowerCap   |=================               |
    1430.377     1042     996.0       53    SwPowerCap   |=================               |
    1481.242     1042     996.0       53    SwPowerCap   |=================               |
    1531.643     1057     993.8       53    SwPowerCap   |=================               |
    1581.838     1057     993.8       53    SwPowerCap   |=================               |
    1632.938     1065     995.0       53    SwPowerCap   |=================               |
    1683.827     1065     995.0       53    SwPowerCap   |=================               |
    1734.222     1102     998.7       53    SwPowerCap   |==================              |
    1784.685     1102     998.7       53    SwPowerCap   |==================              |
    1835.049     1035    1000.1       53    SwPowerCap   |=================               |
    1885.540     1035    1000.1       53    SwPowerCap   |=================               |
    1935.965     1042     998.3       53    SwPowerCap   |=================               |
    1986.897     1042     998.3       53    SwPowerCap   |=================               |
    2037.011     1065     996.4       53    SwPowerCap   |=================               |
    2088.091     1065     996.4       53    SwPowerCap   |=================               |
    2138.311     1080     993.7       53    SwPowerCap   |==================              |
    2188.982     1080     993.7       53    SwPowerCap   |==================              |
    2239.427     1042     992.7       53    SwPowerCap   |=================               |
    2289.934     1042     992.7       53    SwPowerCap   |=================               |
    2340.437     1042     992.1       53    SwPowerCap   |=================               |
    2391.535     1042     992.1       53    SwPowerCap   |=================               |
    2441.792     1065     990.5       53    SwPowerCap   |=================               |
    2491.916     1065     990.5       53    SwPowerCap   |=================               |
    2542.056     1087     990.0       53    SwPowerCap   |==================              |
    2592.596     1087     990.0       53    SwPowerCap   |==================              |
    2642.945     1035     990.7       53    SwPowerCap   |=================               |
    2693.364     1035     990.7       53    SwPowerCap   |=================               |
    2743.915     1042     992.0       53    SwPowerCap   |=================               |
    2794.394     1042     992.0       53    SwPowerCap   |=================               |
    2844.906     1057     990.3       53    SwPowerCap   |=================               |
    2895.016     1057     990.3       53    SwPowerCap   |=================               |
    2946.117     1035     988.6       53    SwPowerCap   |=================               |
    2996.445     1042     988.6       53    SwPowerCap   |=================               |
    3047.520     1042     989.9       53    SwPowerCap   |=================               |
    3097.590     1042     989.9       53    SwPowerCap   |=================               |
    3156.929     1042     989.6       53    SwPowerCap   |=================               |
    3207.393     1057     989.6       53    SwPowerCap   |=================               |
    3257.801     1057     989.6       53    SwPowerCap   |=================               |
    3308.257     1065     990.0       54    SwPowerCap   |=================               |
    3359.162     1065     990.0       54    SwPowerCap   |=================               |
    3409.798     1080     991.5       54    SwPowerCap   |==================              |
    3460.221     1080     991.5       54    SwPowerCap   |==================              |
    3510.589     1095     995.6       54    SwPowerCap   |==================              |
    3560.962     1095     995.6       54    SwPowerCap   |==================              |
    3611.342     1035     993.8       54    SwPowerCap   |=================               |
    3661.645     1035     993.8       54    SwPowerCap   |=================               |
    3712.255     1042     991.1       53    SwPowerCap   |=================               |
    3762.449     1042     991.1       53    SwPowerCap   |=================               |
    3813.041     1050     991.1       53    SwPowerCap   |=================               |
    3863.389     1050     991.1       53    SwPowerCap   |=================               |
    3913.981     1065     993.1       53    SwPowerCap   |=================               |
    3966.264     1065     993.1       53    SwPowerCap   |=================               |
    4067.274     1042     993.4       54    SwPowerCap   |=================               |
    4117.964     1080     993.7       54    SwPowerCap   |==================              |
    4168.294     1080     993.7       54    SwPowerCap   |==================              |
    4218.911     1072     992.6       53    SwPowerCap   |=================               |
    4269.507     1072     992.6       53    SwPowerCap   |=================               |
    4320.231     1080     993.2       53    SwPowerCap   |==================              |
    4371.116     1080     993.2       53    SwPowerCap   |==================              |
    4422.038     1042     993.2       54    SwPowerCap   |=================               |
    4472.345     1042     993.2       54    SwPowerCap   |=================               |
    4522.918     1035     989.3       53    SwPowerCap   |=================               |
    4573.345     1035     989.3       53    SwPowerCap   |=================               |
    4623.692     1042     988.0       53    SwPowerCap   |=================               |
    4674.171     1042     988.0       53    SwPowerCap   |=================               |
Average Runtime: 56895.2 us
Average Throughput: 1236.81 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 70 / 78, task rows: 61 / 67
Allocated device memory
Initialized device memory
Window: 4925.105 ms (96 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4836 J (avg 981.9 W over window)
SM Clock: avg 1014.8 MHz sd 141.2 MHz min 922 MHz max 1965 MHz
Power: avg 909.0 W min 255.799 W max 1000.95 W
Temp: avg 45.8 C min 34 C max 48 C
Throttle: SwPowerCap

Trace (96 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.167     1965     255.8       34          none   |================================|
      51.708     1965     255.8       34          none   |================================|
     102.451     1057     327.5       35          none   |=================               |
     153.296     1057     327.5       35          none   |=================               |
     204.134     1027     403.1       42    SwPowerCap   |=================               |
     254.960     1027     403.1       42    SwPowerCap   |=================               |
     306.791     1027     487.8       43    SwPowerCap   |=================               |
     357.696     1027     487.8       43    SwPowerCap   |=================               |
     408.528     1042     561.5       44    SwPowerCap   |=================               |
     459.313     1042     561.5       44    SwPowerCap   |=================               |
     510.135      922     629.1       44    SwPowerCap   |===============                 |
     560.870      922     629.1       44    SwPowerCap   |===============                 |
     611.733      952     696.9       44    SwPowerCap   |================                |
     662.554      952     696.9       44    SwPowerCap   |================                |
     713.455      975     778.1       45    SwPowerCap   |================                |
     764.342      975     778.1       45    SwPowerCap   |================                |
     815.265     1005     853.5       45    SwPowerCap   |================                |
     866.196     1005     853.5       45    SwPowerCap   |================                |
     917.073      982     926.0       46    SwPowerCap   |================                |
     968.971      982     926.0       46    SwPowerCap   |================                |
    1024.862     1027     999.4       45    SwPowerCap   |=================               |
    1075.800     1027     999.4       45    SwPowerCap   |=================               |
    1126.612      975    1001.0       46    SwPowerCap   |================                |
    1177.547      975    1001.0       46    SwPowerCap   |================                |
    1228.412     1012     996.3       46    SwPowerCap   |================                |
    1279.349     1012     996.3       46    SwPowerCap   |================                |
    1330.286     1020     991.1       46    SwPowerCap   |=================               |
    1381.194     1020     991.1       46    SwPowerCap   |=================               |
    1432.140      967     987.7       46    SwPowerCap   |================                |
    1483.039      967     987.7       46    SwPowerCap   |================                |
    1534.000      982     985.2       46    SwPowerCap   |================                |
    1584.804      982     985.2       46    SwPowerCap   |================                |
    1635.730      982     989.1       46    SwPowerCap   |================                |
    1686.665      997     991.2       46    SwPowerCap   |================                |
    1737.651      997     991.2       46    SwPowerCap   |================                |
    1789.585      990     991.8       47    SwPowerCap   |================                |
    1840.511      990     991.8       47    SwPowerCap   |================                |
    1891.438     1012     991.0       47    SwPowerCap   |================                |
    1942.327     1012     991.0       47    SwPowerCap   |================                |
    1993.287      982     993.2       47    SwPowerCap   |================                |
    2044.198      982     993.2       47    SwPowerCap   |================                |
    2095.167      997     995.1       47    SwPowerCap   |================                |
    2145.990      997     995.1       47    SwPowerCap   |================                |
    2196.938      982     996.6       47    SwPowerCap   |================                |
    2247.814      982     996.6       47    SwPowerCap   |================                |
    2299.817     1020     997.7       47    SwPowerCap   |=================               |
    2350.714     1020     997.7       47    SwPowerCap   |=================               |
    2401.586     1020     997.5       47    SwPowerCap   |=================               |
    2452.435     1020     997.5       47    SwPowerCap   |=================               |
    2503.348     1020     998.2       47    SwPowerCap   |=================               |
    2554.147     1020     998.2       47    SwPowerCap   |=================               |
    2604.984      975     998.4       47    SwPowerCap   |================                |
    2655.651      975     998.4       47    SwPowerCap   |================                |
    2706.565     1020     997.2       47    SwPowerCap   |=================               |
    2757.440     1020     997.2       47    SwPowerCap   |=================               |
    2808.422      982     996.5       47    SwPowerCap   |================                |
    2859.165      982     996.5       47    SwPowerCap   |================                |
    2910.132      982     996.1       47    SwPowerCap   |================                |
    2960.855      982     996.1       47    SwPowerCap   |================                |
    3011.823      997     995.5       47    SwPowerCap   |================                |
    3062.586      997     995.5       47    SwPowerCap   |================                |
    3113.443      982     993.9       47    SwPowerCap   |================                |
    3164.200      982     993.9       47    SwPowerCap   |================                |
    3215.171      975     992.2       47    SwPowerCap   |================                |
    3265.954      975     992.2       47    SwPowerCap   |================                |
    3316.913      982     992.2       47    SwPowerCap   |================                |
    3367.697      982     992.2       47    SwPowerCap   |================                |
    3418.700      967     992.2       47    SwPowerCap   |================                |
    3469.451      967     992.2       47    SwPowerCap   |================                |
    3520.429     1020     990.9       47    SwPowerCap   |=================               |
    3571.196     1020     990.9       47    SwPowerCap   |=================               |
    3622.119      952     991.3       47    SwPowerCap   |================                |
    3672.946      952     991.3       47    SwPowerCap   |================                |
    3724.008      967     991.4       47    SwPowerCap   |================                |
    3774.833      967     991.4       47    SwPowerCap   |================                |
    3825.860     1020     989.5       47    SwPowerCap   |=================               |
    3879.839     1020     989.5       47    SwPowerCap   |=================               |
    3931.730      997     990.0       47    SwPowerCap   |================                |
    3984.678      997     990.0       47    SwPowerCap   |================                |
    4035.564      960     989.8       47    SwPowerCap   |================                |
    4109.669     1035     988.4       47    SwPowerCap   |=================               |
    4160.505     1035     988.4       47    SwPowerCap   |=================               |
    4211.457      997     988.8       47    SwPowerCap   |================                |
    4262.354      997     988.8       47    SwPowerCap   |================                |
    4314.333      967     987.3       47    SwPowerCap   |================                |
    4365.199      967     987.3       47    SwPowerCap   |================                |
    4416.203      982     987.0       47    SwPowerCap   |================                |
    4467.052      982     987.0       47    SwPowerCap   |================                |
    4517.931     1005     988.2       47    SwPowerCap   |================                |
    4568.684     1005     988.2       47    SwPowerCap   |================                |
    4619.632      945     987.8       47    SwPowerCap   |===============                 |
    4670.437      945     987.8       47    SwPowerCap   |===============                 |
    4721.458     1012     987.6       47    SwPowerCap   |================                |
    4772.166     1012     987.6       47    SwPowerCap   |================                |
    4823.188     1020     988.1       48    SwPowerCap   |=================               |
    4873.966     1020     988.1       48    SwPowerCap   |=================               |
Average Runtime: 59726.2 us
Average Throughput: 1178.19 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 70 / 78, task rows: 61 / 67
Allocated device memory
Initialized device memory
Window: 4702.865 ms (91 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4673 J (avg 993.7 W over window)
SM Clock: avg 1083.4 MHz sd 167.4 MHz min 960 MHz max 1965 MHz
Power: avg 904.0 W min 257.771 W max 1017.7 W
Temp: avg 46.6 C min 35 C max 48 C
Throttle: SwPowerCap

Trace (91 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.117     1965     257.8       35          none   |================================|
      51.702     1965     277.6       35          none   |================================|
     102.589     1965     277.6       35          none   |================================|
     153.382     1102     350.1       43    SwPowerCap   |==================              |
     203.643     1102     350.1       43    SwPowerCap   |==================              |
     254.517     1065     440.9       43    SwPowerCap   |=================               |
     305.591     1065     440.9       43    SwPowerCap   |=================               |
     357.350     1072     504.1       44    SwPowerCap   |=================               |
     408.412     1072     504.1       44    SwPowerCap   |=================               |
     460.141     1132     583.8       45    SwPowerCap   |==================              |
     511.230     1132     583.8       45    SwPowerCap   |==================              |
     562.165      982     658.7       46    SwPowerCap   |================                |
     613.212      982     658.7       46    SwPowerCap   |================                |
     664.107     1050     739.3       45    SwPowerCap   |=================               |
     714.654     1050     739.3       45    SwPowerCap   |=================               |
     765.303     1065     815.5       46    SwPowerCap   |=================               |
     816.451     1065     815.5       46    SwPowerCap   |=================               |
     867.172     1042     891.1       47    SwPowerCap   |=================               |
     918.122     1042     891.1       47    SwPowerCap   |=================               |
     968.858     1080     966.9       47    SwPowerCap   |==================              |
    1019.768     1065     966.9       47    SwPowerCap   |=================               |
    1070.692     1065    1017.7       47    SwPowerCap   |=================               |
    1121.640     1117    1008.4       47    SwPowerCap   |==================              |
    1172.423     1117    1008.4       47    SwPowerCap   |==================              |
    1223.286     1080    1002.2       47    SwPowerCap   |==================              |
    1274.089     1080    1002.2       47    SwPowerCap   |==================              |
    1340.106     1012     996.9       47    SwPowerCap   |================                |
    1390.924     1012     996.9       47    SwPowerCap   |================                |
    1441.848     1065     991.7       47    SwPowerCap   |=================               |
    1495.684     1065     991.7       47    SwPowerCap   |=================               |
    1546.484     1117     995.1       47    SwPowerCap   |==================              |
    1597.248     1117     995.1       47    SwPowerCap   |==================              |
    1648.070     1102     996.1       47    SwPowerCap   |==================              |
    1698.909     1102     996.1       47    SwPowerCap   |==================              |
    1749.727     1050     992.3       47    SwPowerCap   |=================               |
    1800.567     1050     992.3       47    SwPowerCap   |=================               |
    1851.302     1042     991.5       47    SwPowerCap   |=================               |
    1902.169     1042     991.5       47    SwPowerCap   |=================               |
    1952.895     1080     991.1       47    SwPowerCap   |==================              |
    2003.776     1080     991.1       47    SwPowerCap   |==================              |
    2054.631     1027     993.3       48    SwPowerCap   |=================               |
    2105.572     1027     993.3       48    SwPowerCap   |=================               |
    2156.206     1057     994.3       47    SwPowerCap   |=================               |
    2207.157     1057     994.3       47    SwPowerCap   |=================               |
    2257.849     1035     994.2       47    SwPowerCap   |=================               |
    2315.904     1035     994.2       47    SwPowerCap   |=================               |
    2366.663     1087     995.1       48    SwPowerCap   |==================              |
    2417.653     1087     995.1       48    SwPowerCap   |==================              |
    2468.402      960     997.6       47    SwPowerCap   |================                |
    2519.315      960     997.6       47    SwPowerCap   |================                |
    2570.092     1035     995.0       47    SwPowerCap   |=================               |
    2621.056     1072     995.0       47    SwPowerCap   |=================               |
    2671.780     1072     995.8       47    SwPowerCap   |=================               |
    2722.810     1072     996.0       47    SwPowerCap   |=================               |
    2773.562     1072     996.0       48    SwPowerCap   |=================               |
    2824.655      967     995.1       48    SwPowerCap   |================                |
    2875.406      967     995.1       48    SwPowerCap   |================                |
    2926.363     1057     993.8       47    SwPowerCap   |=================               |
    2977.100     1057     993.8       47    SwPowerCap   |=================               |
    3028.034     1065     992.8       48    SwPowerCap   |=================               |
    3078.916     1065     992.8       48    SwPowerCap   |=================               |
    3131.906     1065     991.6       48    SwPowerCap   |=================               |
    3182.555     1065     991.6       48    SwPowerCap   |=================               |
    3262.858      982     988.6       48    SwPowerCap   |================                |
    3313.837      982     988.6       48    SwPowerCap   |================                |
    3364.535     1020     989.7       48    SwPowerCap   |=================               |
    3416.440     1020     989.7       48    SwPowerCap   |=================               |
    3467.116     1042     988.7       48    SwPowerCap   |=================               |
    3517.784     1042     988.7       48    SwPowerCap   |=================               |
    3569.473     1027     990.2       47    SwPowerCap   |=================               |
    3620.252     1027     990.2       47    SwPowerCap   |=================               |
    3670.907     1072     989.0       47    SwPowerCap   |=================               |
    3721.789     1080     989.0       47    SwPowerCap   |==================              |
    3772.601     1080     991.5       48    SwPowerCap   |==================              |
    3823.457     1027     990.4       48    SwPowerCap   |=================               |
    3874.162     1027     990.4       48    SwPowerCap   |=================               |
    3925.052     1102     991.8       48    SwPowerCap   |==================              |
    3975.738     1102     991.8       48    SwPowerCap   |==================              |
    4026.563      967     991.0       48    SwPowerCap   |================                |
    4077.386      967     991.0       48    SwPowerCap   |================                |
    4128.283     1050     989.9       47    SwPowerCap   |=================               |
    4178.976     1050     989.9       47    SwPowerCap   |=================               |
    4229.943     1027     991.1       48    SwPowerCap   |=================               |
    4280.621     1027     991.1       48    SwPowerCap   |=================               |
    4334.600     1042     991.1       48    SwPowerCap   |=================               |
    4386.358     1042     991.1       48    SwPowerCap   |=================               |
    4448.593     1065     989.8       48    SwPowerCap   |=================               |
    4499.373     1065     989.8       48    SwPowerCap   |=================               |
    4550.194     1102     990.4       48    SwPowerCap   |==================              |
    4600.960     1102     990.4       48    SwPowerCap   |==================              |
    4651.850     1035     991.3       48    SwPowerCap   |=================               |
Average Runtime: 56869 us
Average Throughput: 1237.38 TFLOP/s
```

</details>

## Transformer Shapes

### 8192x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 4096 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3819.126 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3759 J (avg 984.4 W over window)
SM Clock: avg 1391.3 MHz sd 97.0 MHz min 1342 MHz max 1965 MHz
Power: avg 883.2 W min 228.281 W max 1006.52 W
Temp: avg 55.6 C min 39 C max 58 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.143     1965     228.3       39          none   |================================|
      51.878     1965     228.3       39          none   |================================|
     102.815     1462     304.7       48    SwPowerCap   |========================        |
     153.620     1462     304.7       48    SwPowerCap   |========================        |
     204.536     1350     387.3       50    SwPowerCap   |======================          |
     255.480     1350     387.3       50    SwPowerCap   |======================          |
     306.420     1410     468.1       51    SwPowerCap   |=======================         |
     357.371     1410     468.1       51    SwPowerCap   |=======================         |
     408.260     1410     544.4       53    SwPowerCap   |=======================         |
     459.160     1410     544.4       53    SwPowerCap   |=======================         |
     510.043     1410     637.9       54    SwPowerCap   |=======================         |
     560.980     1410     637.9       54    SwPowerCap   |=======================         |
     611.883     1342     708.4       54    SwPowerCap   |======================          |
     662.930     1342     708.4       54    SwPowerCap   |======================          |
     713.736     1342     781.9       55    SwPowerCap   |======================          |
     764.692     1342     781.9       55    SwPowerCap   |======================          |
     815.479     1365     857.0       55    SwPowerCap   |======================          |
     866.401     1365     857.0       55    SwPowerCap   |======================          |
     917.244     1365     917.0       55    SwPowerCap   |======================          |
     968.100     1365     917.0       55    SwPowerCap   |======================          |
    1019.004     1395    1006.5       56    SwPowerCap   |=======================         |
    1069.802     1395    1006.5       56    SwPowerCap   |=======================         |
    1120.731     1372    1000.3       56    SwPowerCap   |======================          |
    1171.649     1372    1000.3       56    SwPowerCap   |======================          |
    1222.573     1372    1000.6       56    SwPowerCap   |======================          |
    1273.404     1372    1000.6       56    SwPowerCap   |======================          |
    1324.282     1372     999.0       56    SwPowerCap   |======================          |
    1375.155     1372     999.0       56    SwPowerCap   |======================          |
    1426.037     1372     996.0       56    SwPowerCap   |======================          |
    1476.944     1372     996.0       56    SwPowerCap   |======================          |
    1527.773     1372     990.0       56    SwPowerCap   |======================          |
    1578.653     1372     990.0       56    SwPowerCap   |======================          |
    1629.535     1372     991.0       56    SwPowerCap   |======================          |
    1680.545     1372     991.0       56    SwPowerCap   |======================          |
    1731.346     1372     992.2       57    SwPowerCap   |======================          |
    1782.245     1372     992.2       57    SwPowerCap   |======================          |
    1833.014     1372     991.9       57    SwPowerCap   |======================          |
    1883.918     1372     991.9       57    SwPowerCap   |======================          |
    1934.768     1372     991.9       57    SwPowerCap   |======================          |
    1985.680     1372     991.9       57    SwPowerCap   |======================          |
    2036.602     1372     990.6       57    SwPowerCap   |======================          |
    2087.444     1372     990.6       57    SwPowerCap   |======================          |
    2138.365     1372     988.5       57    SwPowerCap   |======================          |
    2189.226     1372     988.5       57    SwPowerCap   |======================          |
    2240.099     1372     988.7       57    SwPowerCap   |======================          |
    2291.002     1372     988.7       57    SwPowerCap   |======================          |
    2341.923     1372     988.9       57    SwPowerCap   |======================          |
    2392.886     1372     988.9       57    SwPowerCap   |======================          |
    2443.789     1372     988.9       57    SwPowerCap   |======================          |
    2494.679     1372     988.9       57    SwPowerCap   |======================          |
    2545.559     1372     989.0       57    SwPowerCap   |======================          |
    2596.502     1372     989.0       57    SwPowerCap   |======================          |
    2647.550     1372     989.2       57    SwPowerCap   |======================          |
    2698.465     1372     989.6       57    SwPowerCap   |======================          |
    2750.287     1372     989.6       57    SwPowerCap   |======================          |
    2801.241     1372     989.9       57    SwPowerCap   |======================          |
    2852.039     1372     989.9       57    SwPowerCap   |======================          |
    2902.968     1372     990.2       58    SwPowerCap   |======================          |
    2953.811     1372     990.2       58    SwPowerCap   |======================          |
    3004.693     1372     990.4       58    SwPowerCap   |======================          |
    3055.617     1372     990.4       58    SwPowerCap   |======================          |
    3106.387     1372     990.6       58    SwPowerCap   |======================          |
    3157.310     1372     990.6       58    SwPowerCap   |======================          |
    3208.194     1372     990.7       58    SwPowerCap   |======================          |
    3259.092     1372     990.7       58    SwPowerCap   |======================          |
    3309.974     1372     990.7       58    SwPowerCap   |======================          |
    3360.907     1372     990.7       58    SwPowerCap   |======================          |
    3411.842     1372     991.1       58    SwPowerCap   |======================          |
    3462.742     1372     991.1       58    SwPowerCap   |======================          |
    3513.650     1372     991.2       58    SwPowerCap   |======================          |
    3564.556     1372     991.2       58    SwPowerCap   |======================          |
    3615.431     1372     991.2       58    SwPowerCap   |======================          |
    3666.516     1372     991.2       58    SwPowerCap   |======================          |
    3717.350     1372     991.3       58    SwPowerCap   |======================          |
    3768.183     1372     991.3       58    SwPowerCap   |======================          |
Average Runtime: 191.12 us
Average Throughput: 1438.25 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 3890.818 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3807 J (avg 978.5 W over window)
SM Clock: avg 1354.5 MHz sd 109.2 MHz min 1275 MHz max 1965 MHz
Power: avg 884.1 W min 237.013 W max 1004.8 W
Temp: avg 49.1 C min 33 C max 52 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.161     1965     237.0       33          none   |================================|
      52.052     1965     237.0       33          none   |================================|
     102.808     1515     303.9       33          none   |=========================       |
     153.783     1515     303.9       33          none   |=========================       |
     204.478     1380     386.5       43    SwPowerCap   |======================          |
     255.333     1380     386.5       43    SwPowerCap   |======================          |
     306.051     1410     469.6       45    SwPowerCap   |=======================         |
     356.885     1410     469.6       45    SwPowerCap   |=======================         |
     407.597     1410     548.9       47    SwPowerCap   |=======================         |
     458.563     1410     548.9       47    SwPowerCap   |=======================         |
     509.295     1305     624.2       47    SwPowerCap   |=====================           |
     560.295     1305     624.2       47    SwPowerCap   |=====================           |
     611.049     1275     694.6       47    SwPowerCap   |=====================           |
     662.050     1275     694.6       47    SwPowerCap   |=====================           |
     712.783     1305     765.4       48    SwPowerCap   |=====================           |
     763.822     1305     765.4       48    SwPowerCap   |=====================           |
     818.580     1342     837.4       48    SwPowerCap   |======================          |
     891.823     1372     912.2       49    SwPowerCap   |======================          |
     942.705     1372     912.2       49    SwPowerCap   |======================          |
     993.615     1372     987.2       49    SwPowerCap   |======================          |
    1044.520     1372     987.2       49    SwPowerCap   |======================          |
    1095.439     1342    1004.8       50    SwPowerCap   |======================          |
    1147.279     1342    1004.8       50    SwPowerCap   |======================          |
    1198.097     1305    1000.5       50    SwPowerCap   |=====================           |
    1248.802     1305    1000.5       50    SwPowerCap   |=====================           |
    1299.574     1305     994.7       50    SwPowerCap   |=====================           |
    1350.325     1305     994.7       50    SwPowerCap   |=====================           |
    1401.059     1357     988.5       50    SwPowerCap   |======================          |
    1451.890     1357     988.5       50    SwPowerCap   |======================          |
    1502.736     1305     985.0       50    SwPowerCap   |=====================           |
    1553.647     1305     985.0       50    SwPowerCap   |=====================           |
    1604.330     1357     988.5       50    SwPowerCap   |======================          |
    1655.260     1357     988.5       50    SwPowerCap   |======================          |
    1705.926     1335     992.3       51    SwPowerCap   |======================          |
    1756.893     1335     992.3       51    SwPowerCap   |======================          |
    1807.572     1357     993.9       51    SwPowerCap   |======================          |
    1858.522     1357     993.9       51    SwPowerCap   |======================          |
    1909.193     1357     992.2       51    SwPowerCap   |======================          |
    1960.176     1357     992.2       51    SwPowerCap   |======================          |
    2010.850     1327     991.8       51    SwPowerCap   |======================          |
    2061.822     1327     991.8       51    SwPowerCap   |======================          |
    2112.484     1342     990.2       51    SwPowerCap   |======================          |
    2163.382     1342     990.2       51    SwPowerCap   |======================          |
    2214.092     1357     990.1       51    SwPowerCap   |======================          |
    2264.844     1357     990.1       51    SwPowerCap   |======================          |
    2315.493     1357     990.7       51    SwPowerCap   |======================          |
    2366.243     1357     990.7       51    SwPowerCap   |======================          |
    2416.918     1305     990.6       51    SwPowerCap   |=====================           |
    2467.798     1305     990.6       51    SwPowerCap   |=====================           |
    2518.543     1305     991.6       51    SwPowerCap   |=====================           |
    2569.500     1305     991.6       51    SwPowerCap   |=====================           |
    2620.170     1305     992.2       51    SwPowerCap   |=====================           |
    2671.115     1305     992.2       51    SwPowerCap   |=====================           |
    2721.788     1357     990.6       51    SwPowerCap   |======================          |
    2772.769     1342     990.6       51    SwPowerCap   |======================          |
    2823.411     1342     989.8       51    SwPowerCap   |======================          |
    2874.390     1357     989.8       51    SwPowerCap   |======================          |
    2925.093     1357     989.8       51    SwPowerCap   |======================          |
    2976.060     1357     988.1       52    SwPowerCap   |======================          |
    3026.736     1357     988.1       52    SwPowerCap   |======================          |
    3077.710     1305     990.0       52    SwPowerCap   |=====================           |
    3128.365     1305     990.0       52    SwPowerCap   |=====================           |
    3179.257     1305     988.8       51    SwPowerCap   |=====================           |
    3229.931     1305     988.8       51    SwPowerCap   |=====================           |
    3280.728     1305     988.7       51    SwPowerCap   |=====================           |
    3331.408     1305     988.7       51    SwPowerCap   |=====================           |
    3382.186     1305     987.8       51    SwPowerCap   |=====================           |
    3432.862     1305     987.8       51    SwPowerCap   |=====================           |
    3483.958     1305     987.6       51    SwPowerCap   |=====================           |
    3534.617     1305     987.6       51    SwPowerCap   |=====================           |
    3585.633     1305     986.8       52    SwPowerCap   |=====================           |
    3636.321     1305     986.8       52    SwPowerCap   |=====================           |
    3687.320     1305     987.3       52    SwPowerCap   |=====================           |
    3738.003     1305     987.3       52    SwPowerCap   |=====================           |
    3788.998     1305     987.9       52    SwPowerCap   |=====================           |
    3839.722     1305     987.9       52    SwPowerCap   |=====================           |
Average Runtime: 194.496 us
Average Throughput: 1413.28 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3813.136 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3756 J (avg 985.2 W over window)
SM Clock: avg 1397.2 MHz sd 96.4 MHz min 1342 MHz max 1965 MHz
Power: avg 889.0 W min 245.238 W max 1004.52 W
Temp: avg 61.8 C min 46 C max 64 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.148     1965     245.2       46          none   |================================|
      51.581     1965     245.2       46          none   |================================|
     102.501     1470     336.0       54    SwPowerCap   |========================        |
     153.348     1470     336.0       54    SwPowerCap   |========================        |
     204.185     1410     408.3       57    SwPowerCap   |=======================         |
     255.039     1410     408.3       57    SwPowerCap   |=======================         |
     305.960     1425     488.0       58    SwPowerCap   |=======================         |
     356.817     1425     488.0       58    SwPowerCap   |=======================         |
     407.624     1425     577.6       60    SwPowerCap   |=======================         |
     458.423     1425     577.6       60    SwPowerCap   |=======================         |
     509.373     1410     653.9       60    SwPowerCap   |=======================         |
     560.136     1410     653.9       60    SwPowerCap   |=======================         |
     610.912     1342     723.9       60    SwPowerCap   |======================          |
     661.690     1342     723.9       60    SwPowerCap   |======================          |
     712.494     1342     793.5       61    SwPowerCap   |======================          |
     763.358     1342     793.5       61    SwPowerCap   |======================          |
     814.228     1372     866.6       61    SwPowerCap   |======================          |
     865.137     1372     866.6       61    SwPowerCap   |======================          |
     915.995     1372     939.2       61    SwPowerCap   |======================          |
     966.837     1372     939.2       61    SwPowerCap   |======================          |
    1017.719     1380     997.6       62    SwPowerCap   |======================          |
    1068.626     1380     997.6       62    SwPowerCap   |======================          |
    1119.491     1380    1004.5       62    SwPowerCap   |======================          |
    1170.351     1380    1004.5       62    SwPowerCap   |======================          |
    1221.228     1380     998.3       62    SwPowerCap   |======================          |
    1272.101     1380     998.3       62    SwPowerCap   |======================          |
    1322.969     1380     993.9       62    SwPowerCap   |======================          |
    1373.892     1380     993.9       62    SwPowerCap   |======================          |
    1424.804     1380     987.8       62    SwPowerCap   |======================          |
    1475.744     1380     987.8       62    SwPowerCap   |======================          |
    1526.495     1380     984.7       63    SwPowerCap   |======================          |
    1577.258     1380     984.7       63    SwPowerCap   |======================          |
    1628.045     1380     988.0       63    SwPowerCap   |======================          |
    1678.834     1380     988.0       63    SwPowerCap   |======================          |
    1729.621     1380     991.7       63    SwPowerCap   |======================          |
    1780.467     1380     991.7       63    SwPowerCap   |======================          |
    1831.307     1380     992.3       63    SwPowerCap   |======================          |
    1882.218     1380     992.3       63    SwPowerCap   |======================          |
    1933.043     1380     993.0       63    SwPowerCap   |======================          |
    1983.925     1380     993.0       63    SwPowerCap   |======================          |
    2034.766     1380     993.4       63    SwPowerCap   |======================          |
    2085.690     1380     993.4       63    SwPowerCap   |======================          |
    2136.541     1380     992.4       63    SwPowerCap   |======================          |
    2187.379     1380     992.4       63    SwPowerCap   |======================          |
    2238.194     1380     992.7       63    SwPowerCap   |======================          |
    2289.040     1380     992.7       63    SwPowerCap   |======================          |
    2339.879     1380     993.0       63    SwPowerCap   |======================          |
    2390.714     1380     993.0       63    SwPowerCap   |======================          |
    2441.537     1380     993.0       63    SwPowerCap   |======================          |
    2492.357     1380     993.0       63    SwPowerCap   |======================          |
    2543.098     1380     993.1       63    SwPowerCap   |======================          |
    2593.852     1380     993.1       63    SwPowerCap   |======================          |
    2644.561     1380     993.3       64    SwPowerCap   |======================          |
    2695.343     1372     993.3       64    SwPowerCap   |======================          |
    2746.110     1372     993.3       64    SwPowerCap   |======================          |
    2796.931     1372     993.3       64    SwPowerCap   |======================          |
    2847.708     1372     993.2       64    SwPowerCap   |======================          |
    2898.543     1372     993.0       64    SwPowerCap   |======================          |
    2949.338     1372     993.0       64    SwPowerCap   |======================          |
    3000.164     1372     992.9       64    SwPowerCap   |======================          |
    3050.966     1372     992.9       64    SwPowerCap   |======================          |
    3101.798     1372     992.7       64    SwPowerCap   |======================          |
    3152.585     1372     992.7       64    SwPowerCap   |======================          |
    3203.429     1372     992.6       64    SwPowerCap   |======================          |
    3254.219     1372     992.6       64    SwPowerCap   |======================          |
    3305.042     1372     992.4       64    SwPowerCap   |======================          |
    3355.839     1372     992.4       64    SwPowerCap   |======================          |
    3406.643     1372     992.3       64    SwPowerCap   |======================          |
    3457.344     1372     992.3       64    SwPowerCap   |======================          |
    3508.231     1372     992.3       64    SwPowerCap   |======================          |
    3558.942     1372     992.3       64    SwPowerCap   |======================          |
    3609.735     1372     992.2       64    SwPowerCap   |======================          |
    3660.420     1372     992.2       64    SwPowerCap   |======================          |
    3711.243     1372     992.1       64    SwPowerCap   |======================          |
    3761.923     1372     992.1       64    SwPowerCap   |======================          |
Average Runtime: 191.645 us
Average Throughput: 1434.31 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 3867.496 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3835 J (avg 991.6 W over window)
SM Clock: avg 1408.9 MHz sd 115.2 MHz min 1327 MHz max 1965 MHz
Power: avg 887.8 W min 228.107 W max 1014.44 W
Temp: avg 56.0 C min 40 C max 58 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.144     1965     228.1       40          none   |================================|
      51.890     1965     263.2       49          none   |================================|
     102.656     1965     263.2       49          none   |================================|
     153.593     1462     358.3       51    SwPowerCap   |========================        |
     204.464     1462     358.3       51    SwPowerCap   |========================        |
     255.397     1462     446.9       52    SwPowerCap   |========================        |
     306.278     1462     446.9       52    SwPowerCap   |========================        |
     357.168     1410     527.7       54    SwPowerCap   |=======================         |
     408.112     1410     527.7       54    SwPowerCap   |=======================         |
     459.028     1425     607.8       54    SwPowerCap   |=======================         |
     509.854     1425     607.8       54    SwPowerCap   |=======================         |
     560.789     1327     677.8       54    SwPowerCap   |======================          |
     611.617     1327     677.8       54    SwPowerCap   |======================          |
     662.474     1342     764.1       55    SwPowerCap   |======================          |
     713.221     1342     764.1       55    SwPowerCap   |======================          |
     764.169     1387     824.0       55    SwPowerCap   |=======================         |
     814.885     1387     824.0       55    SwPowerCap   |=======================         |
     865.933     1387     897.1       55    SwPowerCap   |=======================         |
     916.706     1387     897.1       55    SwPowerCap   |=======================         |
     967.686     1387     956.6       56    SwPowerCap   |=======================         |
    1018.485     1387     956.6       56    SwPowerCap   |=======================         |
    1069.363     1387    1014.4       56    SwPowerCap   |=======================         |
    1120.160     1387    1014.4       56    SwPowerCap   |=======================         |
    1171.050     1387    1003.7       56    SwPowerCap   |=======================         |
    1221.921     1387    1003.7       56    SwPowerCap   |=======================         |
    1272.879     1387     993.7       56    SwPowerCap   |=======================         |
    1323.766     1387     993.7       56    SwPowerCap   |=======================         |
    1374.659     1387     988.7       56    SwPowerCap   |=======================         |
    1425.574     1387     988.7       56    SwPowerCap   |=======================         |
    1476.537     1387     984.8       56    SwPowerCap   |=======================         |
    1527.396     1387     984.8       56    SwPowerCap   |=======================         |
    1578.323     1387     987.0       57    SwPowerCap   |=======================         |
    1629.277     1387     987.0       57    SwPowerCap   |=======================         |
    1680.166     1387     990.1       57    SwPowerCap   |=======================         |
    1731.160     1387     990.1       57    SwPowerCap   |=======================         |
    1782.107     1387     990.8       57    SwPowerCap   |=======================         |
    1833.021     1387     990.8       57    SwPowerCap   |=======================         |
    1883.958     1387     991.1       57    SwPowerCap   |=======================         |
    1934.871     1387     991.1       57    SwPowerCap   |=======================         |
    1985.770     1387     991.8       57    SwPowerCap   |=======================         |
    2036.694     1387     991.8       57    SwPowerCap   |=======================         |
    2087.723     1380     992.8       57    SwPowerCap   |======================          |
    2138.675     1380     992.8       57    SwPowerCap   |======================          |
    2189.616     1365     993.5       57    SwPowerCap   |======================          |
    2240.554     1365     993.5       57    SwPowerCap   |======================          |
    2291.535     1387     994.1       57    SwPowerCap   |=======================         |
    2342.468     1387     994.1       57    SwPowerCap   |=======================         |
    2393.403     1380     994.3       57    SwPowerCap   |======================          |
    2444.311     1380     994.3       57    SwPowerCap   |======================          |
    2495.243     1380     993.4       57    SwPowerCap   |======================          |
    2546.137     1380     993.4       57    SwPowerCap   |======================          |
    2596.171     1380     992.5       57    SwPowerCap   |======================          |
    2647.006     1380     992.5       57    SwPowerCap   |======================          |
    2697.922     1365     993.1       57    SwPowerCap   |======================          |
    2748.769     1365     993.1       57    SwPowerCap   |======================          |
    2799.698     1380     992.8       57    SwPowerCap   |======================          |
    2850.622     1387     992.8       57    SwPowerCap   |=======================         |
    2901.532     1387     992.3       58    SwPowerCap   |=======================         |
    2952.386     1365     992.3       58    SwPowerCap   |======================          |
    3003.260     1365     992.1       58    SwPowerCap   |======================          |
    3054.164     1380     991.7       58    SwPowerCap   |======================          |
    3105.057     1380     991.7       58    SwPowerCap   |======================          |
    3156.002     1387     991.6       58    SwPowerCap   |=======================         |
    3206.870     1387     991.6       58    SwPowerCap   |=======================         |
    3257.794     1380     991.0       58    SwPowerCap   |======================          |
    3308.756     1380     991.0       58    SwPowerCap   |======================          |
    3359.644     1380     990.5       58    SwPowerCap   |======================          |
    3410.511     1380     990.5       58    SwPowerCap   |======================          |
    3461.441     1387     990.6       58    SwPowerCap   |=======================         |
    3512.358     1387     990.6       58    SwPowerCap   |=======================         |
    3563.235     1387     991.3       58    SwPowerCap   |=======================         |
    3613.275     1387     991.3       58    SwPowerCap   |=======================         |
    3664.056     1387     991.1       58    SwPowerCap   |=======================         |
    3714.955     1387     991.1       58    SwPowerCap   |=======================         |
    3765.841     1365     991.2       58    SwPowerCap   |======================          |
    3816.763     1365     991.2       58    SwPowerCap   |======================          |
Average Runtime: 191.861 us
Average Throughput: 1432.69 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3765.879 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3733 J (avg 991.4 W over window)
SM Clock: avg 1419.3 MHz sd 113.7 MHz min 1342 MHz max 1965 MHz
Power: avg 885.2 W min 223.527 W max 1010.73 W
Temp: avg 44.5 C min 28 C max 47 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.147     1965     223.5       28          none   |================================|
      51.756     1965     267.2       37          none   |================================|
     102.595     1965     267.2       37          none   |================================|
     153.472     1410     357.8       38    SwPowerCap   |=======================         |
     204.328     1410     357.8       38    SwPowerCap   |=======================         |
     255.211     1447     443.0       40    SwPowerCap   |========================        |
     306.155     1447     443.0       40    SwPowerCap   |========================        |
     357.073     1447     522.4       42    SwPowerCap   |========================        |
     408.009     1447     522.4       42    SwPowerCap   |========================        |
     458.886     1417     585.8       42    SwPowerCap   |=======================         |
     509.809     1417     585.8       42    SwPowerCap   |=======================         |
     560.618     1342     669.9       42    SwPowerCap   |======================          |
     611.528     1342     669.9       42    SwPowerCap   |======================          |
     662.495     1372     744.8       43    SwPowerCap   |======================          |
     713.416     1372     744.8       43    SwPowerCap   |======================          |
     764.311     1380     821.0       43    SwPowerCap   |======================          |
     815.228     1380     821.0       43    SwPowerCap   |======================          |
     866.132     1387     895.2       44    SwPowerCap   |=======================         |
     917.092     1387     895.2       44    SwPowerCap   |=======================         |
     968.047     1410     971.9       44    SwPowerCap   |=======================         |
    1018.903     1410     971.9       44    SwPowerCap   |=======================         |
    1069.860     1402    1010.7       44    SwPowerCap   |=======================         |
    1120.687     1402    1010.7       44    SwPowerCap   |=======================         |
    1171.646     1380    1002.9       44    SwPowerCap   |======================          |
    1222.478     1380    1002.9       44    SwPowerCap   |======================          |
    1273.390     1402     998.2       45    SwPowerCap   |=======================         |
    1324.314     1402     998.2       45    SwPowerCap   |=======================         |
    1375.310     1402     994.1       45    SwPowerCap   |=======================         |
    1426.203     1402     994.1       45    SwPowerCap   |=======================         |
    1477.071     1402     990.8       45    SwPowerCap   |=======================         |
    1527.987     1402     990.8       45    SwPowerCap   |=======================         |
    1578.818     1395     992.7       45    SwPowerCap   |=======================         |
    1629.756     1395     992.7       45    SwPowerCap   |=======================         |
    1680.657     1402     995.2       45    SwPowerCap   |=======================         |
    1731.531     1402     995.2       45    SwPowerCap   |=======================         |
    1782.445     1402     995.5       45    SwPowerCap   |=======================         |
    1833.382     1402     995.5       45    SwPowerCap   |=======================         |
    1884.306     1402     995.5       46    SwPowerCap   |=======================         |
    1935.251     1402     995.5       46    SwPowerCap   |=======================         |
    1986.123     1402     994.5       46    SwPowerCap   |=======================         |
    2036.986     1402     994.5       46    SwPowerCap   |=======================         |
    2087.878     1402     994.2       46    SwPowerCap   |=======================         |
    2138.705     1402     994.2       46    SwPowerCap   |=======================         |
    2189.605     1380     993.5       46    SwPowerCap   |======================          |
    2240.472     1380     993.5       46    SwPowerCap   |======================          |
    2291.363     1395     994.4       46    SwPowerCap   |=======================         |
    2342.236     1395     994.4       46    SwPowerCap   |=======================         |
    2393.114     1402     994.7       46    SwPowerCap   |=======================         |
    2443.995     1402     994.7       46    SwPowerCap   |=======================         |
    2494.852     1395     993.6       46    SwPowerCap   |=======================         |
    2545.718     1395     993.6       46    SwPowerCap   |=======================         |
    2596.517     1380     993.1       46    SwPowerCap   |======================          |
    2646.580     1395     993.1       46    SwPowerCap   |=======================         |
    2697.375     1395     993.1       46    SwPowerCap   |=======================         |
    2748.259     1402     993.1       46    SwPowerCap   |=======================         |
    2799.131     1402     993.3       46    SwPowerCap   |=======================         |
    2850.068     1380     993.3       46    SwPowerCap   |======================          |
    2900.963     1380     993.3       46    SwPowerCap   |======================          |
    2951.880     1380     992.6       46    SwPowerCap   |======================          |
    3002.838     1380     992.6       46    SwPowerCap   |======================          |
    3053.707     1402     992.6       47    SwPowerCap   |=======================         |
    3104.530     1402     992.6       47    SwPowerCap   |=======================         |
    3155.259     1402     993.4       47    SwPowerCap   |=======================         |
    3205.996     1402     993.4       47    SwPowerCap   |=======================         |
    3256.896     1380     993.4       47    SwPowerCap   |======================          |
    3307.691     1380     993.4       47    SwPowerCap   |======================          |
    3358.728     1380     992.6       47    SwPowerCap   |======================          |
    3409.527     1380     992.6       47    SwPowerCap   |======================          |
    3460.511     1395     993.0       47    SwPowerCap   |=======================         |
    3511.281     1395     993.0       47    SwPowerCap   |=======================         |
    3562.159     1402     993.8       47    SwPowerCap   |=======================         |
    3612.883     1402     993.8       47    SwPowerCap   |=======================         |
    3663.875     1380     993.4       47    SwPowerCap   |======================          |
    3714.673     1380     993.4       47    SwPowerCap   |======================          |
Average Runtime: 188.234 us
Average Throughput: 1460.3 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3815.593 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3768 J (avg 987.6 W over window)
SM Clock: avg 1410.0 MHz sd 115.3 MHz min 1312 MHz max 1965 MHz
Power: avg 885.2 W min 222.344 W max 1018.63 W
Temp: avg 51.2 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.131     1965     222.3       35          none   |================================|
      51.912     1965     259.0       35          none   |================================|
     102.752     1965     259.0       35          none   |================================|
     153.495     1470     351.6       45    SwPowerCap   |========================        |
     204.305     1470     351.6       45    SwPowerCap   |========================        |
     255.115     1410     437.0       47    SwPowerCap   |=======================         |
     305.864     1410     437.0       47    SwPowerCap   |=======================         |
     356.679     1425     518.6       48    SwPowerCap   |=======================         |
     407.461     1425     518.6       48    SwPowerCap   |=======================         |
     458.309     1432     598.0       49    SwPowerCap   |=======================         |
     509.186     1432     598.0       49    SwPowerCap   |=======================         |
     560.195     1312     673.6       50    SwPowerCap   |=====================           |
     611.049     1312     673.6       50    SwPowerCap   |=====================           |
     661.920     1380     743.9       50    SwPowerCap   |======================          |
     712.819     1380     743.9       50    SwPowerCap   |======================          |
     763.699     1380     818.2       50    SwPowerCap   |======================          |
     814.574     1380     818.2       50    SwPowerCap   |======================          |
     865.431     1387     894.4       51    SwPowerCap   |=======================         |
     916.309     1387     894.4       51    SwPowerCap   |=======================         |
     967.190     1395     969.7       51    SwPowerCap   |=======================         |
    1018.070     1395     969.7       51    SwPowerCap   |=======================         |
    1068.892     1380    1018.6       51    SwPowerCap   |======================          |
    1119.759     1380    1018.6       51    SwPowerCap   |======================          |
    1170.523     1387    1003.7       52    SwPowerCap   |=======================         |
    1221.312     1387    1003.7       52    SwPowerCap   |=======================         |
    1272.144     1387     999.5       52    SwPowerCap   |=======================         |
    1322.943     1387     999.5       52    SwPowerCap   |=======================         |
    1373.829     1380     993.8       52    SwPowerCap   |======================          |
    1424.657     1380     993.8       52    SwPowerCap   |======================          |
    1475.624     1380     990.0       52    SwPowerCap   |======================          |
    1526.507     1380     990.0       52    SwPowerCap   |======================          |
    1577.483     1387     989.1       52    SwPowerCap   |=======================         |
    1628.384     1387     989.1       52    SwPowerCap   |=======================         |
    1679.348     1380     992.5       52    SwPowerCap   |======================          |
    1730.270     1380     992.5       52    SwPowerCap   |======================          |
    1781.192     1380     993.3       52    SwPowerCap   |======================          |
    1832.120     1380     993.3       52    SwPowerCap   |======================          |
    1883.088     1380     991.4       52    SwPowerCap   |======================          |
    1933.958     1380     991.4       52    SwPowerCap   |======================          |
    1984.829     1380     990.7       52    SwPowerCap   |======================          |
    2035.731     1380     990.7       52    SwPowerCap   |======================          |
    2086.620     1387     990.4       53    SwPowerCap   |=======================         |
    2137.508     1380     990.4       53    SwPowerCap   |======================          |
    2188.344     1380     991.5       53    SwPowerCap   |======================          |
    2239.189     1380     991.5       53    SwPowerCap   |======================          |
    2290.053     1380     992.3       53    SwPowerCap   |======================          |
    2340.852     1380     992.1       53    SwPowerCap   |======================          |
    2391.777     1380     992.1       53    SwPowerCap   |======================          |
    2442.636     1387     991.9       53    SwPowerCap   |=======================         |
    2493.582     1387     991.9       53    SwPowerCap   |=======================         |
    2544.435     1380     991.1       53    SwPowerCap   |======================          |
    2594.471     1380     991.1       53    SwPowerCap   |======================          |
    2645.375     1380     990.7       53    SwPowerCap   |======================          |
    2696.345     1380     990.7       53    SwPowerCap   |======================          |
    2747.248     1380     991.8       53    SwPowerCap   |======================          |
    2798.197     1380     991.8       53    SwPowerCap   |======================          |
    2849.118     1380     992.0       53    SwPowerCap   |======================          |
    2900.066     1380     992.0       53    SwPowerCap   |======================          |
    2950.945     1380     992.0       53    SwPowerCap   |======================          |
    3001.819     1380     992.0       53    SwPowerCap   |======================          |
    3052.782     1380     991.8       53    SwPowerCap   |======================          |
    3103.697     1380     991.8       53    SwPowerCap   |======================          |
    3154.583     1387     991.2       53    SwPowerCap   |=======================         |
    3205.385     1387     991.2       53    SwPowerCap   |=======================         |
    3256.200     1395     992.0       54    SwPowerCap   |=======================         |
    3307.009     1395     992.0       54    SwPowerCap   |=======================         |
    3357.759     1380     992.2       54    SwPowerCap   |======================          |
    3408.616     1380     992.2       54    SwPowerCap   |======================          |
    3459.441     1387     992.1       54    SwPowerCap   |=======================         |
    3510.310     1387     992.1       54    SwPowerCap   |=======================         |
    3561.274     1387     991.8       54    SwPowerCap   |=======================         |
    3612.145     1387     991.8       54    SwPowerCap   |=======================         |
    3663.027     1387     991.6       54    SwPowerCap   |=======================         |
    3713.929     1387     991.6       54    SwPowerCap   |=======================         |
    3764.823     1387     990.0       54    SwPowerCap   |=======================         |
Average Runtime: 190.728 us
Average Throughput: 1441.2 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3899.698 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3853 J (avg 988.0 W over window)
SM Clock: avg 1272.0 MHz sd 98.1 MHz min 1200 MHz max 1965 MHz
Power: avg 887.8 W min 224.072 W max 1013.12 W
Temp: avg 47.5 C min 31 C max 50 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.265     1965     224.1       31          none   |================================|
      51.828     1590     224.1       31          none   |==========================      |
     102.497     1590     270.8       40          none   |==========================      |
     153.456     1207     270.8       40          none   |====================            |
     204.150     1207     369.7       41    SwPowerCap   |====================            |
     255.063     1297     447.0       43    SwPowerCap   |=====================           |
     305.724     1297     447.0       43    SwPowerCap   |=====================           |
     356.712     1297     528.6       44    SwPowerCap   |=====================           |
     407.398     1297     528.6       44    SwPowerCap   |=====================           |
     458.254     1297     608.9       45    SwPowerCap   |=====================           |
     508.941     1297     608.9       45    SwPowerCap   |=====================           |
     559.798     1200     678.3       46    SwPowerCap   |====================            |
     610.428     1200     678.3       46    SwPowerCap   |====================            |
     661.376     1260     752.1       46    SwPowerCap   |=====================           |
     712.081     1260     752.1       46    SwPowerCap   |=====================           |
     762.934     1245     828.0       47    SwPowerCap   |====================            |
     813.617     1245     828.0       47    SwPowerCap   |====================            |
     864.513     1260     887.7       47    SwPowerCap   |=====================           |
     915.188     1260     887.7       47    SwPowerCap   |=====================           |
     966.128     1267     975.9       47    SwPowerCap   |=====================           |
    1016.821     1267     975.9       47    SwPowerCap   |=====================           |
    1067.703     1260    1013.1       48    SwPowerCap   |=====================           |
    1118.368     1260    1013.1       48    SwPowerCap   |=====================           |
    1169.312     1252     996.6       48    SwPowerCap   |====================            |
    1220.005     1252     996.6       48    SwPowerCap   |====================            |
    1270.907     1252     999.4       48    SwPowerCap   |====================            |
    1361.272     1252     994.2       48    SwPowerCap   |====================            |
    1411.918     1252     994.2       48    SwPowerCap   |====================            |
    1462.886     1252     991.1       48    SwPowerCap   |====================            |
    1513.537     1252     991.1       48    SwPowerCap   |====================            |
    1564.390     1252     991.5       48    SwPowerCap   |====================            |
    1615.058     1252     991.5       48    SwPowerCap   |====================            |
    1666.036     1252     993.6       48    SwPowerCap   |====================            |
    1716.662     1252     993.6       48    SwPowerCap   |====================            |
    1767.421     1252     993.6       48    SwPowerCap   |====================            |
    1818.069     1252     993.6       48    SwPowerCap   |====================            |
    1868.919     1245     994.1       49    SwPowerCap   |====================            |
    1919.578     1245     994.1       49    SwPowerCap   |====================            |
    1970.490     1252     994.0       49    SwPowerCap   |====================            |
    2021.136     1252     994.0       49    SwPowerCap   |====================            |
    2072.065     1252     993.9       49    SwPowerCap   |====================            |
    2122.728     1252     993.9       49    SwPowerCap   |====================            |
    2173.703     1252     994.0       49    SwPowerCap   |====================            |
    2224.335     1252     994.0       49    SwPowerCap   |====================            |
    2275.288     1252     994.0       49    SwPowerCap   |====================            |
    2325.976     1252     994.0       49    SwPowerCap   |====================            |
    2376.923     1252     994.2       49    SwPowerCap   |====================            |
    2427.598     1252     994.2       49    SwPowerCap   |====================            |
    2478.450     1252     994.2       49    SwPowerCap   |====================            |
    2529.063     1252     994.2       49    SwPowerCap   |====================            |
    2579.845     1245     994.1       49    SwPowerCap   |====================            |
    2630.441     1245     994.1       49    SwPowerCap   |====================            |
    2681.225     1245     994.2       49    SwPowerCap   |====================            |
    2731.821     1245     994.2       49    SwPowerCap   |====================            |
    2782.673     1252     994.1       49    SwPowerCap   |====================            |
    2833.430     1252     994.1       49    SwPowerCap   |====================            |
    2884.212     1252     994.2       50    SwPowerCap   |====================            |
    2934.994     1252     994.2       50    SwPowerCap   |====================            |
    2985.796     1245     994.3       50    SwPowerCap   |====================            |
    3036.619     1245     994.3       50    SwPowerCap   |====================            |
    3087.425     1237     993.4       50    SwPowerCap   |====================            |
    3138.191     1237     993.4       50    SwPowerCap   |====================            |
    3188.979     1275     993.4       50    SwPowerCap   |=====================           |
    3239.770     1275     993.4       50    SwPowerCap   |=====================           |
    3290.574     1260     993.4       50    SwPowerCap   |=====================           |
    3341.361     1260     993.4       50    SwPowerCap   |=====================           |
    3392.210     1252     993.3       50    SwPowerCap   |====================            |
    3442.987     1252     993.3       50    SwPowerCap   |====================            |
    3493.724     1260     993.3       50    SwPowerCap   |=====================           |
    3544.530     1260     993.3       50    SwPowerCap   |=====================           |
    3595.222     1252     993.2       50    SwPowerCap   |====================            |
    3645.966     1252     993.2       50    SwPowerCap   |====================            |
    3696.810     1245     993.1       50    SwPowerCap   |====================            |
    3747.478     1245     993.1       50    SwPowerCap   |====================            |
    3798.203     1260     993.0       50    SwPowerCap   |=====================           |
    3848.845     1260     993.0       50    SwPowerCap   |=====================           |
Average Runtime: 195.081 us
Average Throughput: 1409.05 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3807.956 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3760 J (avg 987.6 W over window)
SM Clock: avg 1397.3 MHz sd 95.1 MHz min 1327 MHz max 1965 MHz
Power: avg 881.7 W min 236.058 W max 1003.09 W
Temp: avg 60.8 C min 45 C max 63 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.135     1965     236.1       45          none   |================================|
      51.647     1965     236.1       45          none   |================================|
     102.306     1417     324.2       55    SwPowerCap   |=======================         |
     153.205     1417     324.2       55    SwPowerCap   |=======================         |
     203.887     1380     387.0       56    SwPowerCap   |======================          |
     254.697     1380     387.0       56    SwPowerCap   |======================          |
     305.389     1432     487.1       58    SwPowerCap   |=======================         |
     356.239     1432     487.1       58    SwPowerCap   |=======================         |
     406.929     1417     551.4       59    SwPowerCap   |=======================         |
     457.747     1417     551.4       59    SwPowerCap   |=======================         |
     508.425     1327     644.0       60    SwPowerCap   |======================          |
     559.306     1327     644.0       60    SwPowerCap   |======================          |
     610.005     1372     712.8       59    SwPowerCap   |======================          |
     660.943     1372     712.8       59    SwPowerCap   |======================          |
     711.743     1380     771.6       60    SwPowerCap   |======================          |
     762.675     1380     771.6       60    SwPowerCap   |======================          |
     813.360     1380     857.6       60    SwPowerCap   |======================          |
     864.303     1380     857.6       60    SwPowerCap   |======================          |
     914.984     1380     930.1       61    SwPowerCap   |======================          |
     965.927     1380     930.1       61    SwPowerCap   |======================          |
    1016.632     1380    1003.1       61    SwPowerCap   |======================          |
    1067.562     1380    1003.1       61    SwPowerCap   |======================          |
    1118.242     1380     996.6       61    SwPowerCap   |======================          |
    1169.130     1380     996.6       61    SwPowerCap   |======================          |
    1219.795     1380     995.6       61    SwPowerCap   |======================          |
    1270.630     1380     995.6       61    SwPowerCap   |======================          |
    1321.302     1380     992.0       61    SwPowerCap   |======================          |
    1372.135     1380     992.0       61    SwPowerCap   |======================          |
    1422.788     1380     986.8       61    SwPowerCap   |======================          |
    1473.607     1380     986.8       61    SwPowerCap   |======================          |
    1524.298     1380     981.9       61    SwPowerCap   |======================          |
    1575.173     1380     981.9       61    SwPowerCap   |======================          |
    1625.854     1380     984.3       62    SwPowerCap   |======================          |
    1675.929     1380     984.3       62    SwPowerCap   |======================          |
    1726.503     1380     984.8       62    SwPowerCap   |======================          |
    1777.380     1380     984.8       62    SwPowerCap   |======================          |
    1828.025     1380     985.1       62    SwPowerCap   |======================          |
    1878.945     1380     985.1       62    SwPowerCap   |======================          |
    1929.504     1380     985.4       62    SwPowerCap   |======================          |
    1980.380     1380     985.4       62    SwPowerCap   |======================          |
    2031.012     1380     985.1       62    SwPowerCap   |======================          |
    2081.867     1380     985.1       62    SwPowerCap   |======================          |
    2132.505     1380     985.3       62    SwPowerCap   |======================          |
    2183.379     1380     985.3       62    SwPowerCap   |======================          |
    2234.023     1380     985.5       62    SwPowerCap   |======================          |
    2284.744     1380     985.5       62    SwPowerCap   |======================          |
    2335.381     1380     985.6       62    SwPowerCap   |======================          |
    2386.173     1380     985.6       62    SwPowerCap   |======================          |
    2436.814     1380     985.8       62    SwPowerCap   |======================          |
    2487.591     1380     985.8       62    SwPowerCap   |======================          |
    2538.241     1380     986.0       62    SwPowerCap   |======================          |
    2589.073     1380     986.0       62    SwPowerCap   |======================          |
    2639.721     1380     986.2       62    SwPowerCap   |======================          |
    2690.740     1380     986.2       62    SwPowerCap   |======================          |
    2741.383     1380     986.4       62    SwPowerCap   |======================          |
    2792.246     1380     986.4       62    SwPowerCap   |======================          |
    2842.956     1380     986.5       62    SwPowerCap   |======================          |
    2893.842     1380     986.5       62    SwPowerCap   |======================          |
    2944.522     1380     986.6       62    SwPowerCap   |======================          |
    2995.466     1380     986.6       62    SwPowerCap   |======================          |
    3046.120     1380     986.7       62    SwPowerCap   |======================          |
    3097.037     1380     987.1       62    SwPowerCap   |======================          |
    3147.700     1380     987.1       63    SwPowerCap   |======================          |
    3198.566     1380     987.3       63    SwPowerCap   |======================          |
    3249.247     1380     987.3       63    SwPowerCap   |======================          |
    3300.040     1380     987.6       63    SwPowerCap   |======================          |
    3350.699     1380     987.6       63    SwPowerCap   |======================          |
    3401.520     1380     987.8       63    SwPowerCap   |======================          |
    3452.185     1380     987.8       63    SwPowerCap   |======================          |
    3502.979     1380     987.8       63    SwPowerCap   |======================          |
    3553.643     1380     987.8       63    SwPowerCap   |======================          |
    3604.524     1380     988.0       63    SwPowerCap   |======================          |
    3655.190     1380     988.0       63    SwPowerCap   |======================          |
    3706.242     1380     988.1       63    SwPowerCap   |======================          |
    3756.898     1380     988.1       63    SwPowerCap   |======================          |
Average Runtime: 190.474 us
Average Throughput: 1443.12 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 3871.207 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3775 J (avg 975.3 W over window)
SM Clock: avg 1386.1 MHz sd 98.1 MHz min 1320 MHz max 1965 MHz
Power: avg 885.2 W min 238.555 W max 1002.81 W
Temp: avg 62.3 C min 46 C max 65 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.142     1965     238.6       46          none   |================================|
      53.443     1965     238.6       46          none   |================================|
     106.322     1470     306.9       56          none   |========================        |
     157.066     1470     306.9       56          none   |========================        |
     208.010     1395     386.9       57    SwPowerCap   |=======================         |
     258.875     1395     386.9       57    SwPowerCap   |=======================         |
     309.818     1402     469.8       58    SwPowerCap   |=======================         |
     360.681     1402     469.8       58    SwPowerCap   |=======================         |
     411.610     1402     549.1       60    SwPowerCap   |=======================         |
     462.548     1402     549.1       60    SwPowerCap   |=======================         |
     513.453     1402     626.2       61    SwPowerCap   |=======================         |
     564.353     1402     626.2       61    SwPowerCap   |=======================         |
     615.243     1320     713.4       61    SwPowerCap   |=====================           |
     666.167     1320     713.4       61    SwPowerCap   |=====================           |
     717.182     1342     784.2       61    SwPowerCap   |======================          |
     768.129     1342     784.2       61    SwPowerCap   |======================          |
     818.944     1380     855.7       61    SwPowerCap   |======================          |
     869.878     1380     855.7       61    SwPowerCap   |======================          |
     920.699     1380     915.3       62    SwPowerCap   |======================          |
     971.614     1380     915.3       62    SwPowerCap   |======================          |
    1022.503     1380    1002.8       62    SwPowerCap   |======================          |
    1073.363     1380    1002.8       62    SwPowerCap   |======================          |
    1124.289     1380    1001.3       62    SwPowerCap   |======================          |
    1175.079     1380    1001.3       62    SwPowerCap   |======================          |
    1226.000     1380    1000.8       63    SwPowerCap   |======================          |
    1276.806     1380    1000.8       63    SwPowerCap   |======================          |
    1327.743     1380     999.2       63    SwPowerCap   |======================          |
    1378.672     1380     999.2       63    SwPowerCap   |======================          |
    1429.549     1365     993.4       63    SwPowerCap   |======================          |
    1480.385     1365     993.4       63    SwPowerCap   |======================          |
    1531.358     1357     988.6       63    SwPowerCap   |======================          |
    1582.148     1357     988.6       63    SwPowerCap   |======================          |
    1633.161     1342     987.6       63    SwPowerCap   |======================          |
    1684.097     1365     987.6       63    SwPowerCap   |======================          |
    1735.118     1365     990.5       63    SwPowerCap   |======================          |
    1785.893     1365     993.1       63    SwPowerCap   |======================          |
    1836.892     1365     993.1       63    SwPowerCap   |======================          |
    1887.686     1365     992.6       63    SwPowerCap   |======================          |
    1938.625     1365     992.6       63    SwPowerCap   |======================          |
    1989.389     1372     992.8       64    SwPowerCap   |======================          |
    2040.310     1372     992.8       64    SwPowerCap   |======================          |
    2091.061     1357     993.0       64    SwPowerCap   |======================          |
    2141.997     1357     993.0       64    SwPowerCap   |======================          |
    2192.766     1342     991.8       64    SwPowerCap   |======================          |
    2243.766     1342     991.8       64    SwPowerCap   |======================          |
    2294.549     1342     990.5       64    SwPowerCap   |======================          |
    2345.602     1342     990.5       64    SwPowerCap   |======================          |
    2396.375     1365     989.7       64    SwPowerCap   |======================          |
    2447.451     1365     989.7       64    SwPowerCap   |======================          |
    2498.176     1372     989.8       64    SwPowerCap   |======================          |
    2549.213     1372     989.8       64    SwPowerCap   |======================          |
    2599.980     1365     990.2       64    SwPowerCap   |======================          |
    2651.037     1365     990.2       64    SwPowerCap   |======================          |
    2701.942     1365     991.0       64    SwPowerCap   |======================          |
    2751.990     1365     991.0       64    SwPowerCap   |======================          |
    2802.764     1342     990.5       64    SwPowerCap   |======================          |
    2853.772     1342     990.5       64    SwPowerCap   |======================          |
    2904.550     1380     990.4       64    SwPowerCap   |======================          |
    2955.521     1380     990.4       64    SwPowerCap   |======================          |
    3006.284     1365     990.2       64    SwPowerCap   |======================          |
    3057.217     1365     990.2       64    SwPowerCap   |======================          |
    3107.991     1365     989.9       64    SwPowerCap   |======================          |
    3158.909     1365     989.9       64    SwPowerCap   |======================          |
    3209.682     1365     990.6       64    SwPowerCap   |======================          |
    3260.690     1365     990.6       64    SwPowerCap   |======================          |
    3311.467     1365     991.6       64    SwPowerCap   |======================          |
    3362.470     1365     991.6       64    SwPowerCap   |======================          |
    3413.249     1365     992.5       64    SwPowerCap   |======================          |
    3464.194     1365     992.5       64    SwPowerCap   |======================          |
    3515.024     1365     992.2       65    SwPowerCap   |======================          |
    3565.931     1365     992.2       65    SwPowerCap   |======================          |
    3616.798     1365     991.9       65    SwPowerCap   |======================          |
    3667.689     1365     991.9       65    SwPowerCap   |======================          |
    3718.556     1365     991.4       65    SwPowerCap   |======================          |
    3769.484     1365     991.4       65    SwPowerCap   |======================          |
    3820.320     1365     991.2       65    SwPowerCap   |======================          |
Average Runtime: 192.631 us
Average Throughput: 1426.96 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 3864.717 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3856 J (avg 997.9 W over window)
SM Clock: avg 1401.8 MHz sd 133.3 MHz min 1327 MHz max 1965 MHz
Power: avg 881.3 W min 233.382 W max 1006.91 W
Temp: avg 44.6 C min 28 C max 47 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.222     1965     233.4       28          none   |================================|
      51.507     1965     233.4       28          none   |================================|
     102.246     1965     283.7       37    SwPowerCap   |================================|
     153.168     1965     283.7       37    SwPowerCap   |================================|
     203.864     1380     385.9       39    SwPowerCap   |======================          |
     254.845     1380     385.9       39    SwPowerCap   |======================          |
     305.562     1402     465.3       41    SwPowerCap   |=======================         |
     356.558     1402     465.3       41    SwPowerCap   |=======================         |
     407.267     1402     543.5       42    SwPowerCap   |=======================         |
     458.246     1402     543.5       42    SwPowerCap   |=======================         |
     508.936     1402     605.4       42    SwPowerCap   |=======================         |
     559.129     1402     605.4       42    SwPowerCap   |=======================         |
     609.888     1327     691.8       43    SwPowerCap   |======================          |
     660.963     1327     691.8       43    SwPowerCap   |======================          |
     711.694     1372     767.5       43    SwPowerCap   |======================          |
     762.687     1372     767.5       43    SwPowerCap   |======================          |
     813.432     1357     840.8       44    SwPowerCap   |======================          |
     864.376     1357     840.8       44    SwPowerCap   |======================          |
     915.117     1357     901.3       44    SwPowerCap   |======================          |
     966.041     1357     901.3       44    SwPowerCap   |======================          |
    1016.814     1357     976.2       44    SwPowerCap   |======================          |
    1067.761     1357     976.2       44    SwPowerCap   |======================          |
    1118.511     1380    1006.9       45    SwPowerCap   |======================          |
    1169.514     1380    1006.9       45    SwPowerCap   |======================          |
    1220.286     1365    1000.8       45    SwPowerCap   |======================          |
    1270.321     1365    1000.8       45    SwPowerCap   |======================          |
    1321.066     1365     997.3       45    SwPowerCap   |======================          |
    1372.139     1365     997.3       45    SwPowerCap   |======================          |
    1422.883     1365     992.4       45    SwPowerCap   |======================          |
    1473.946     1365     992.4       45    SwPowerCap   |======================          |
    1524.781     1365     989.5       45    SwPowerCap   |======================          |
    1575.838     1365     992.2       45    SwPowerCap   |======================          |
    1628.581     1365     992.2       45    SwPowerCap   |======================          |
    1679.575     1372     992.2       46    SwPowerCap   |======================          |
    1730.274     1372     992.2       46    SwPowerCap   |======================          |
    1781.228     1372     992.9       46    SwPowerCap   |======================          |
    1831.928     1372     992.9       46    SwPowerCap   |======================          |
    1882.789     1372     992.4       46    SwPowerCap   |======================          |
    1933.486     1372     992.4       46    SwPowerCap   |======================          |
    1984.348     1372     992.1       46    SwPowerCap   |======================          |
    2035.070     1372     992.1       46    SwPowerCap   |======================          |
    2085.929     1372     991.3       46    SwPowerCap   |======================          |
    2136.646     1372     991.3       46    SwPowerCap   |======================          |
    2187.430     1372     991.1       46    SwPowerCap   |======================          |
    2238.233     1372     991.1       46    SwPowerCap   |======================          |
    2289.050     1372     990.8       46    SwPowerCap   |======================          |
    2339.879     1372     990.8       46    SwPowerCap   |======================          |
    2390.686     1372     990.6       46    SwPowerCap   |======================          |
    2441.492     1372     990.6       46    SwPowerCap   |======================          |
    2492.322     1372     990.5       46    SwPowerCap   |======================          |
    2543.334     1372     990.5       46    SwPowerCap   |======================          |
    2594.172     1372     991.0       47    SwPowerCap   |======================          |
    2645.057     1372     991.0       47    SwPowerCap   |======================          |
    2695.890     1372     991.2       47    SwPowerCap   |======================          |
    2746.692     1372     991.2       47    SwPowerCap   |======================          |
    2797.433     1372     991.2       47    SwPowerCap   |======================          |
    2848.273     1372     991.2       47    SwPowerCap   |======================          |
    2898.966     1372     991.3       47    SwPowerCap   |======================          |
    2949.760     1372     991.3       47    SwPowerCap   |======================          |
    3000.436     1365     991.4       47    SwPowerCap   |======================          |
    3051.234     1365     991.4       47    SwPowerCap   |======================          |
    3101.936     1365     991.3       47    SwPowerCap   |======================          |
    3152.882     1365     991.3       47    SwPowerCap   |======================          |
    3203.557     1365     990.8       47    SwPowerCap   |======================          |
    3254.552     1365     990.8       47    SwPowerCap   |======================          |
    3305.266     1365     990.7       47    SwPowerCap   |======================          |
    3356.273     1365     990.7       47    SwPowerCap   |======================          |
    3406.940     1372     990.9       47    SwPowerCap   |======================          |
    3457.986     1372     990.9       47    SwPowerCap   |======================          |
    3508.682     1372     991.0       47    SwPowerCap   |======================          |
    3559.711     1372     991.0       47    SwPowerCap   |======================          |
    3610.433     1372     991.0       47    SwPowerCap   |======================          |
    3661.435     1372     991.0       47    SwPowerCap   |======================          |
    3712.137     1365     991.0       47    SwPowerCap   |======================          |
    3763.054     1365     991.0       47    SwPowerCap   |======================          |
    3813.760     1365     990.6       47    SwPowerCap   |======================          |
Average Runtime: 193.654 us
Average Throughput: 1419.43 TFLOP/s
```

</details>

### 16384x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 4096 * 4096
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3818.847 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3771 J (avg 987.7 W over window)
SM Clock: avg 1372.7 MHz sd 99.3 MHz min 1327 MHz max 1965 MHz
Power: avg 889.2 W min 249.634 W max 1007.01 W
Temp: avg 57.8 C min 43 C max 60 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.139     1965     249.6       43          none   |================================|
      53.400     1965     249.6       43          none   |================================|
     104.340     1350     334.5       51          none   |======================          |
     155.259     1350     334.5       51    SwPowerCap   |======================          |
     206.208     1350     409.3       53    SwPowerCap   |======================          |
     257.086     1350     409.3       53    SwPowerCap   |======================          |
     307.962     1395     484.9       54    SwPowerCap   |=======================         |
     358.860     1395     484.9       54    SwPowerCap   |=======================         |
     409.763     1402     567.8       56    SwPowerCap   |=======================         |
     460.583     1402     567.8       56    SwPowerCap   |=======================         |
     511.558     1395     647.3       57    SwPowerCap   |=======================         |
     562.453     1395     647.3       57    SwPowerCap   |=======================         |
     613.294     1327     715.7       57    SwPowerCap   |======================          |
     664.273     1327     715.7       57    SwPowerCap   |======================          |
     715.136     1350     775.7       57    SwPowerCap   |======================          |
     766.064     1350     775.7       57    SwPowerCap   |======================          |
     816.929     1365     863.9       57    SwPowerCap   |======================          |
     867.842     1365     863.9       57    SwPowerCap   |======================          |
     918.784     1365     936.1       58    SwPowerCap   |======================          |
     969.681     1365     936.1       58    SwPowerCap   |======================          |
    1020.580     1372     998.5       58    SwPowerCap   |======================          |
    1071.469     1372     998.5       58    SwPowerCap   |======================          |
    1122.286     1357    1007.0       58    SwPowerCap   |======================          |
    1173.239     1357    1007.0       58    SwPowerCap   |======================          |
    1224.190     1357    1006.1       58    SwPowerCap   |======================          |
    1275.094     1357    1006.1       58    SwPowerCap   |======================          |
    1325.977     1357    1001.5       58    SwPowerCap   |======================          |
    1376.975     1357    1001.5       58    SwPowerCap   |======================          |
    1427.913     1342     996.4       58    SwPowerCap   |======================          |
    1478.718     1342     996.4       58    SwPowerCap   |======================          |
    1529.581     1357     989.7       58    SwPowerCap   |======================          |
    1580.454     1357     989.7       58    SwPowerCap   |======================          |
    1631.278     1342     992.9       59    SwPowerCap   |======================          |
    1682.210     1342     992.9       59    SwPowerCap   |======================          |
    1732.957     1365     996.0       59    SwPowerCap   |======================          |
    1783.837     1365     996.0       59    SwPowerCap   |======================          |
    1834.666     1365     996.7       59    SwPowerCap   |======================          |
    1885.584     1365     996.7       59    SwPowerCap   |======================          |
    1936.493     1342     995.4       59    SwPowerCap   |======================          |
    1987.425     1342     995.4       59    SwPowerCap   |======================          |
    2038.373     1357     993.3       59    SwPowerCap   |======================          |
    2089.272     1357     993.3       59    SwPowerCap   |======================          |
    2140.175     1357     993.0       59    SwPowerCap   |======================          |
    2191.085     1357     993.0       59    SwPowerCap   |======================          |
    2241.919     1342     993.6       59    SwPowerCap   |======================          |
    2292.844     1342     993.6       59    SwPowerCap   |======================          |
    2343.585     1350     994.8       59    SwPowerCap   |======================          |
    2394.664     1350     994.8       59    SwPowerCap   |======================          |
    2445.449     1342     994.5       59    SwPowerCap   |======================          |
    2496.364     1342     994.5       59    SwPowerCap   |======================          |
    2547.098     1342     994.3       59    SwPowerCap   |======================          |
    2598.084     1342     994.3       59    SwPowerCap   |======================          |
    2648.833     1365     993.6       59    SwPowerCap   |======================          |
    2699.718     1365     993.6       59    SwPowerCap   |======================          |
    2750.504     1342     992.5       59    SwPowerCap   |======================          |
    2801.514     1342     992.5       59    SwPowerCap   |======================          |
    2852.297     1365     992.5       59    SwPowerCap   |======================          |
    2903.382     1357     992.5       59    SwPowerCap   |======================          |
    2954.138     1357     992.1       59    SwPowerCap   |======================          |
    3005.096     1350     992.1       59    SwPowerCap   |======================          |
    3055.877     1350     993.8       59    SwPowerCap   |======================          |
    3106.832     1365     993.1       60    SwPowerCap   |======================          |
    3157.655     1365     993.1       60    SwPowerCap   |======================          |
    3208.641     1342     992.6       60    SwPowerCap   |======================          |
    3259.526     1342     992.6       60    SwPowerCap   |======================          |
    3310.425     1342     991.6       60    SwPowerCap   |======================          |
    3361.361     1342     991.6       60    SwPowerCap   |======================          |
    3412.220     1357     991.2       60    SwPowerCap   |======================          |
    3462.968     1357     991.2       60    SwPowerCap   |======================          |
    3513.881     1365     992.9       60    SwPowerCap   |======================          |
    3564.712     1365     992.9       60    SwPowerCap   |======================          |
    3615.557     1342     992.9       60    SwPowerCap   |======================          |
    3666.486     1342     992.9       60    SwPowerCap   |======================          |
    3717.242     1357     993.3       60    SwPowerCap   |======================          |
    3768.157     1357     993.3       60    SwPowerCap   |======================          |
Average Runtime: 379.755 us
Average Throughput: 1447.66 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 3865.651 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3753 J (avg 971.1 W over window)
SM Clock: avg 1343.8 MHz sd 114.6 MHz min 1282 MHz max 1965 MHz
Power: avg 877.9 W min 257.761 W max 1006.69 W
Temp: avg 51.0 C min 36 C max 53 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.150     1965     257.8       36          none   |================================|
      52.471     1965     257.8       36          none   |================================|
     103.436     1605     313.9       36          none   |==========================      |
     154.352     1605     313.9       36          none   |==========================      |
     205.194     1372     388.8       46    SwPowerCap   |======================          |
     256.080     1372     388.8       46    SwPowerCap   |======================          |
     306.955     1380     470.9       48    SwPowerCap   |======================          |
     357.830     1380     470.9       48    SwPowerCap   |======================          |
     408.713     1372     546.7       49    SwPowerCap   |======================          |
     459.598     1372     546.7       49    SwPowerCap   |======================          |
     510.447     1372     621.7       50    SwPowerCap   |======================          |
     561.370     1372     621.7       50    SwPowerCap   |======================          |
     612.192     1282     691.2       50    SwPowerCap   |=====================           |
     663.093     1282     691.2       50    SwPowerCap   |=====================           |
     713.954     1305     763.4       50    SwPowerCap   |=====================           |
     764.778     1305     763.4       50    SwPowerCap   |=====================           |
     815.659     1305     834.8       51    SwPowerCap   |=====================           |
     866.414     1305     834.8       51    SwPowerCap   |=====================           |
     917.198     1305     906.1       51    SwPowerCap   |=====================           |
     968.035     1342     980.8       51    SwPowerCap   |======================          |
    1018.790     1342     980.8       51    SwPowerCap   |======================          |
    1069.675     1305    1006.7       52    SwPowerCap   |=====================           |
    1120.583     1305    1006.7       52    SwPowerCap   |=====================           |
    1171.547     1305     994.8       52    SwPowerCap   |=====================           |
    1222.406     1305     994.8       52    SwPowerCap   |=====================           |
    1273.289     1305     989.5       52    SwPowerCap   |=====================           |
    1324.139     1305     989.5       52    SwPowerCap   |=====================           |
    1374.985     1342     984.6       52    SwPowerCap   |======================          |
    1425.777     1342     984.6       52    SwPowerCap   |======================          |
    1476.664     1305     980.1       52    SwPowerCap   |=====================           |
    1527.408     1305     980.1       52    SwPowerCap   |=====================           |
    1578.328     1305     981.2       52    SwPowerCap   |=====================           |
    1629.087     1305     981.2       52    SwPowerCap   |=====================           |
    1679.168     1305     983.1       52    SwPowerCap   |=====================           |
    1729.900     1305     983.1       52    SwPowerCap   |=====================           |
    1780.892     1305     982.8       52    SwPowerCap   |=====================           |
    1831.634     1305     982.8       52    SwPowerCap   |=====================           |
    1882.577     1305     983.0       52    SwPowerCap   |=====================           |
    1933.535     1305     983.0       52    SwPowerCap   |=====================           |
    1984.648     1305     980.8       52    SwPowerCap   |=====================           |
    2035.408     1305     980.8       52    SwPowerCap   |=====================           |
    2086.377     1342     979.5       52    SwPowerCap   |======================          |
    2137.085     1342     979.5       52    SwPowerCap   |======================          |
    2188.081     1342     983.0       53    SwPowerCap   |======================          |
    2238.844     1342     983.0       53    SwPowerCap   |======================          |
    2289.833     1305     983.0       53    SwPowerCap   |=====================           |
    2340.575     1305     983.0       53    SwPowerCap   |=====================           |
    2391.624     1305     981.9       53    SwPowerCap   |=====================           |
    2442.369     1305     981.9       53    SwPowerCap   |=====================           |
    2493.396     1305     981.5       53    SwPowerCap   |=====================           |
    2544.134     1305     981.5       53    SwPowerCap   |=====================           |
    2595.142     1305     981.1       53    SwPowerCap   |=====================           |
    2645.890     1305     981.1       53    SwPowerCap   |=====================           |
    2696.931     1305     978.6       53    SwPowerCap   |=====================           |
    2747.658     1305     978.6       53    SwPowerCap   |=====================           |
    2798.623     1305     978.5       53    SwPowerCap   |=====================           |
    2849.317     1305     978.5       53    SwPowerCap   |=====================           |
    2900.164     1342     982.0       53    SwPowerCap   |======================          |
    2950.899     1342     982.0       53    SwPowerCap   |======================          |
    3001.725     1305     982.8       53    SwPowerCap   |=====================           |
    3052.457     1305     982.8       53    SwPowerCap   |=====================           |
    3102.523     1305     982.9       53    SwPowerCap   |=====================           |
    3153.268     1305     982.9       53    SwPowerCap   |=====================           |
    3204.325     1305     978.6       53    SwPowerCap   |=====================           |
    3255.051     1305     978.6       53    SwPowerCap   |=====================           |
    3306.076     1357     979.6       53    SwPowerCap   |======================          |
    3356.892     1357     979.6       53    SwPowerCap   |======================          |
    3407.961     1305     980.6       53    SwPowerCap   |=====================           |
    3458.698     1305     980.6       53    SwPowerCap   |=====================           |
    3509.733     1305     981.4       53    SwPowerCap   |=====================           |
    3560.472     1305     981.4       53    SwPowerCap   |=====================           |
    3611.467     1305     981.8       53    SwPowerCap   |=====================           |
    3662.237     1305     981.8       53    SwPowerCap   |=====================           |
    3713.263     1305     981.8       53    SwPowerCap   |=====================           |
    3763.957     1305     981.8       53    SwPowerCap   |=====================           |
    3814.892     1357     983.6       53    SwPowerCap   |======================          |
Average Runtime: 387.58 us
Average Throughput: 1418.43 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3817.667 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3807 J (avg 997.3 W over window)
SM Clock: avg 1399.8 MHz sd 134.9 MHz min 1350 MHz max 1965 MHz
Power: avg 887.1 W min 263.748 W max 1014.84 W
Temp: avg 63.8 C min 49 C max 66 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.167     1965     263.7       50          none   |================================|
      52.042     1965     263.7       50          none   |================================|
     102.934     1965     318.0       49          none   |================================|
     153.789     1965     318.0       49          none   |================================|
     204.737     1417     401.4       59    SwPowerCap   |=======================         |
     255.663     1417     401.4       59    SwPowerCap   |=======================         |
     306.576     1402     475.9       61    SwPowerCap   |=======================         |
     357.662     1402     475.9       61    SwPowerCap   |=======================         |
     408.507     1380     551.6       62    SwPowerCap   |======================          |
     459.365     1380     551.6       62    SwPowerCap   |======================          |
     510.173     1410     628.6       63    SwPowerCap   |=======================         |
     561.035     1410     628.6       63    SwPowerCap   |=======================         |
     611.906     1380     703.8       63    SwPowerCap   |======================          |
     662.782     1350     703.8       63    SwPowerCap   |======================          |
     713.720     1350     763.7       63    SwPowerCap   |======================          |
     764.630     1365     834.1       63    SwPowerCap   |======================          |
     815.555     1365     834.1       63    SwPowerCap   |======================          |
     866.514     1350     918.5       64    SwPowerCap   |======================          |
     917.488     1350     918.5       64    SwPowerCap   |======================          |
     968.457     1350     992.1       64    SwPowerCap   |======================          |
    1019.398     1350     992.1       64    SwPowerCap   |======================          |
    1070.317     1350    1014.8       64    SwPowerCap   |======================          |
    1121.169     1350    1014.8       64    SwPowerCap   |======================          |
    1172.107     1365    1005.0       64    SwPowerCap   |======================          |
    1223.032     1365    1005.0       64    SwPowerCap   |======================          |
    1274.000     1350    1000.5       65    SwPowerCap   |======================          |
    1324.887     1350    1000.5       65    SwPowerCap   |======================          |
    1375.954     1372     995.9       65    SwPowerCap   |======================          |
    1426.788     1372     995.9       65    SwPowerCap   |======================          |
    1477.583     1365     991.6       65    SwPowerCap   |======================          |
    1528.433     1365     991.6       65    SwPowerCap   |======================          |
    1579.260     1365     988.3       65    SwPowerCap   |======================          |
    1630.130     1365     988.3       65    SwPowerCap   |======================          |
    1681.032     1350     991.9       65    SwPowerCap   |======================          |
    1731.906     1350     991.9       65    SwPowerCap   |======================          |
    1782.850     1372     993.7       65    SwPowerCap   |======================          |
    1833.748     1372     993.7       65    SwPowerCap   |======================          |
    1884.632     1372     992.7       65    SwPowerCap   |======================          |
    1935.503     1372     992.7       65    SwPowerCap   |======================          |
    1986.371     1365     991.3       65    SwPowerCap   |======================          |
    2037.290     1365     991.3       65    SwPowerCap   |======================          |
    2088.153     1365     991.1       65    SwPowerCap   |======================          |
    2139.022     1365     991.1       65    SwPowerCap   |======================          |
    2189.901     1365     990.8       65    SwPowerCap   |======================          |
    2240.778     1365     990.8       65    SwPowerCap   |======================          |
    2291.659     1365     989.4       65    SwPowerCap   |======================          |
    2342.624     1365     989.4       65    SwPowerCap   |======================          |
    2393.443     1365     990.1       65    SwPowerCap   |======================          |
    2444.247     1365     990.1       65    SwPowerCap   |======================          |
    2495.009     1365     990.1       65    SwPowerCap   |======================          |
    2545.708     1365     990.1       65    SwPowerCap   |======================          |
    2596.569     1357     990.4       65    SwPowerCap   |======================          |
    2647.352     1357     990.4       65    SwPowerCap   |======================          |
    2698.281     1365     989.3       65    SwPowerCap   |======================          |
    2749.148     1365     989.3       65    SwPowerCap   |======================          |
    2800.034     1372     988.9       65    SwPowerCap   |======================          |
    2850.903     1372     988.9       65    SwPowerCap   |======================          |
    2901.783     1365     988.6       66    SwPowerCap   |======================          |
    2952.663     1365     988.6       66    SwPowerCap   |======================          |
    3003.675     1365     989.2       66    SwPowerCap   |======================          |
    3054.574     1365     989.2       66    SwPowerCap   |======================          |
    3105.514     1365     989.6       66    SwPowerCap   |======================          |
    3156.454     1365     989.6       66    SwPowerCap   |======================          |
    3207.374     1372     990.0       66    SwPowerCap   |======================          |
    3258.247     1372     990.0       66    SwPowerCap   |======================          |
    3309.180     1372     990.9       66    SwPowerCap   |======================          |
    3360.114     1372     990.9       66    SwPowerCap   |======================          |
    3410.934     1365     991.9       66    SwPowerCap   |======================          |
    3461.666     1365     991.9       66    SwPowerCap   |======================          |
    3512.482     1365     990.9       66    SwPowerCap   |======================          |
    3563.230     1365     990.9       66    SwPowerCap   |======================          |
    3614.147     1365     990.4       66    SwPowerCap   |======================          |
    3664.910     1365     990.4       66    SwPowerCap   |======================          |
    3715.927     1365     990.7       66    SwPowerCap   |======================          |
    3766.705     1372     990.3       66    SwPowerCap   |======================          |
Average Runtime: 379.512 us
Average Throughput: 1448.59 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 3798.843 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3780 J (avg 995.1 W over window)
SM Clock: avg 1398.7 MHz sd 136.6 MHz min 1297 MHz max 1965 MHz
Power: avg 885.6 W min 253.249 W max 1012.55 W
Temp: avg 58.0 C min 43 C max 60 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.134     1965     253.2       43          none   |================================|
      52.041     1965     253.2       43          none   |================================|
     102.979     1965     302.1       53          none   |================================|
     153.673     1965     302.1       53          none   |================================|
     204.486     1425     371.3       54    SwPowerCap   |=======================         |
     255.190     1425     371.3       54    SwPowerCap   |=======================         |
     306.038     1402     462.8       55    SwPowerCap   |=======================         |
     356.815     1402     462.8       55    SwPowerCap   |=======================         |
     407.770     1410     535.7       56    SwPowerCap   |=======================         |
     458.613     1402     535.7       56    SwPowerCap   |=======================         |
     509.478     1402     619.1       57    SwPowerCap   |=======================         |
     560.323     1297     691.3       57    SwPowerCap   |=====================           |
     611.125     1297     691.3       56    SwPowerCap   |=====================           |
     661.973     1357     751.1       57    SwPowerCap   |======================          |
     712.726     1357     751.1       57    SwPowerCap   |======================          |
     763.578     1357     834.4       57    SwPowerCap   |======================          |
     814.388     1357     834.4       57    SwPowerCap   |======================          |
     865.258     1365     907.4       58    SwPowerCap   |======================          |
     916.099     1365     907.4       58    SwPowerCap   |======================          |
     966.962     1365     982.2       58    SwPowerCap   |======================          |
    1017.849     1365     982.2       58    SwPowerCap   |======================          |
    1068.648     1365    1012.6       58    SwPowerCap   |======================          |
    1119.524     1365    1012.6       58    SwPowerCap   |======================          |
    1170.260     1365    1002.8       58    SwPowerCap   |======================          |
    1221.103     1365    1002.8       58    SwPowerCap   |======================          |
    1271.874     1365     997.4       58    SwPowerCap   |======================          |
    1322.779     1365     997.4       58    SwPowerCap   |======================          |
    1373.604     1365     992.4       59    SwPowerCap   |======================          |
    1424.617     1365     992.4       59    SwPowerCap   |======================          |
    1475.424     1365     988.4       59    SwPowerCap   |======================          |
    1526.294     1365     988.4       59    SwPowerCap   |======================          |
    1577.160     1365     988.9       59    SwPowerCap   |======================          |
    1627.970     1365     988.9       59    SwPowerCap   |======================          |
    1678.852     1365     993.7       59    SwPowerCap   |======================          |
    1736.735     1365     993.7       59    SwPowerCap   |======================          |
    1810.910     1365     995.0       59    SwPowerCap   |======================          |
    1863.695     1365     995.3       59    SwPowerCap   |======================          |
    1915.773     1365     995.3       59    SwPowerCap   |======================          |
    1966.592     1365     995.1       59    SwPowerCap   |======================          |
    2017.532     1365     995.1       59    SwPowerCap   |======================          |
    2068.324     1365     994.8       59    SwPowerCap   |======================          |
    2119.226     1365     994.8       59    SwPowerCap   |======================          |
    2170.038     1365     995.0       59    SwPowerCap   |======================          |
    2220.973     1365     995.0       59    SwPowerCap   |======================          |
    2271.892     1365     994.4       59    SwPowerCap   |======================          |
    2322.875     1365     994.4       59    SwPowerCap   |======================          |
    2373.759     1365     994.6       59    SwPowerCap   |======================          |
    2424.726     1365     994.6       59    SwPowerCap   |======================          |
    2475.649     1365     994.3       59    SwPowerCap   |======================          |
    2526.582     1365     994.3       59    SwPowerCap   |======================          |
    2577.488     1357     994.5       59    SwPowerCap   |======================          |
    2628.306     1357     994.5       59    SwPowerCap   |======================          |
    2679.231     1365     994.9       60    SwPowerCap   |======================          |
    2729.971     1365     994.9       60    SwPowerCap   |======================          |
    2780.890     1357     994.2       59    SwPowerCap   |======================          |
    2831.767     1357     994.2       59    SwPowerCap   |======================          |
    2882.667     1365     994.6       60    SwPowerCap   |======================          |
    2933.585     1365     994.6       60    SwPowerCap   |======================          |
    2984.483     1357     994.5       60    SwPowerCap   |======================          |
    3035.428     1357     994.5       60    SwPowerCap   |======================          |
    3086.223     1365     993.5       60    SwPowerCap   |======================          |
    3137.182     1365     993.5       60    SwPowerCap   |======================          |
    3187.969     1365     993.6       60    SwPowerCap   |======================          |
    3238.883     1365     993.6       60    SwPowerCap   |======================          |
    3289.701     1365     994.5       60    SwPowerCap   |======================          |
    3340.660     1365     994.5       60    SwPowerCap   |======================          |
    3391.563     1365     994.1       60    SwPowerCap   |======================          |
    3442.638     1365     994.1       60    SwPowerCap   |======================          |
    3493.541     1365     994.1       60    SwPowerCap   |======================          |
    3544.511     1365     994.1       60    SwPowerCap   |======================          |
    3595.431     1365     993.8       60    SwPowerCap   |======================          |
    3646.276     1365     993.8       60    SwPowerCap   |======================          |
    3697.196     1365     993.6       60    SwPowerCap   |======================          |
    3747.972     1365     993.6       60    SwPowerCap   |======================          |
Average Runtime: 380.024 us
Average Throughput: 1446.63 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3766.825 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3734 J (avg 991.4 W over window)
SM Clock: avg 1410.9 MHz sd 135.0 MHz min 1237 MHz max 1965 MHz
Power: avg 882.1 W min 240.723 W max 1009.77 W
Temp: avg 46.6 C min 31 C max 49 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.137     1965     240.7       31          none   |================================|
      51.893     1965     240.7       31          none   |================================|
     102.841     1965     291.7       40          none   |================================|
     153.717     1965     291.7       40          none   |================================|
     204.697     1372     372.7       42    SwPowerCap   |======================          |
     255.583     1372     372.7       42    SwPowerCap   |======================          |
     306.426     1417     451.9       44    SwPowerCap   |=======================         |
     357.366     1417     451.9       44    SwPowerCap   |=======================         |
     408.098     1425     531.9       45    SwPowerCap   |=======================         |
     458.978     1237     531.9       45    SwPowerCap   |====================            |
     509.830     1237     610.3       45    SwPowerCap   |====================            |
     560.872     1357     681.2       45    SwPowerCap   |======================          |
     611.770     1357     681.2       45    SwPowerCap   |======================          |
     662.752     1372     752.8       46    SwPowerCap   |======================          |
     713.657     1372     752.8       46    SwPowerCap   |======================          |
     764.562     1380     814.6       46    SwPowerCap   |======================          |
     815.512     1380     814.6       46    SwPowerCap   |======================          |
     866.415     1380     903.2       46    SwPowerCap   |======================          |
     917.267     1380     903.2       46    SwPowerCap   |======================          |
     968.131     1395     977.9       47    SwPowerCap   |=======================         |
    1019.077     1395     977.9       47    SwPowerCap   |=======================         |
    1069.874     1380    1009.8       47    SwPowerCap   |======================          |
    1120.776     1380    1009.8       47    SwPowerCap   |======================          |
    1171.582     1380     997.8       47    SwPowerCap   |======================          |
    1222.518     1380     997.8       47    SwPowerCap   |======================          |
    1273.402     1395     993.5       47    SwPowerCap   |=======================         |
    1324.248     1395     993.5       47    SwPowerCap   |=======================         |
    1375.104     1380     987.9       47    SwPowerCap   |======================          |
    1425.908     1380     987.9       47    SwPowerCap   |======================          |
    1480.998     1380     984.4       47    SwPowerCap   |======================          |
    1531.835     1380     984.4       47    SwPowerCap   |======================          |
    1581.873     1380     990.5       47    SwPowerCap   |======================          |
    1632.740     1380     990.5       47    SwPowerCap   |======================          |
    1683.580     1380     992.1       47    SwPowerCap   |======================          |
    1734.403     1380     992.1       47    SwPowerCap   |======================          |
    1785.248     1380     993.1       48    SwPowerCap   |======================          |
    1836.067     1380     993.1       48    SwPowerCap   |======================          |
    1886.893     1380     991.5       48    SwPowerCap   |======================          |
    1937.708     1380     991.5       48    SwPowerCap   |======================          |
    1988.559     1402     991.7       48    SwPowerCap   |=======================         |
    2039.409     1402     991.7       48    SwPowerCap   |=======================         |
    2090.159     1380     991.5       48    SwPowerCap   |======================          |
    2140.999     1380     991.5       48    SwPowerCap   |======================          |
    2191.778     1380     992.3       48    SwPowerCap   |======================          |
    2242.545     1380     992.3       48    SwPowerCap   |======================          |
    2293.397     1380     990.9       48    SwPowerCap   |======================          |
    2344.103     1380     990.9       48    SwPowerCap   |======================          |
    2394.933     1380     992.2       48    SwPowerCap   |======================          |
    2445.659     1380     992.2       48    SwPowerCap   |======================          |
    2496.553     1380     992.7       48    SwPowerCap   |======================          |
    2547.388     1380     992.7       48    SwPowerCap   |======================          |
    2598.393     1380     992.6       48    SwPowerCap   |======================          |
    2649.099     1380     992.6       48    SwPowerCap   |======================          |
    2700.118     1380     992.9       48    SwPowerCap   |======================          |
    2750.841     1380     992.9       48    SwPowerCap   |======================          |
    2801.932     1380     992.1       48    SwPowerCap   |======================          |
    2852.657     1380     992.1       48    SwPowerCap   |======================          |
    2903.550     1380     992.6       48    SwPowerCap   |======================          |
    2954.247     1380     992.6       48    SwPowerCap   |======================          |
    3005.087     1380     993.2       48    SwPowerCap   |======================          |
    3055.788     1380     993.2       48    SwPowerCap   |======================          |
    3106.628     1380     992.3       48    SwPowerCap   |======================          |
    3157.379     1380     992.3       48    SwPowerCap   |======================          |
    3208.237     1395     994.7       49    SwPowerCap   |=======================         |
    3259.011     1395     994.7       49    SwPowerCap   |=======================         |
    3309.764     1380     994.4       49    SwPowerCap   |======================          |
    3360.589     1395     994.4       49    SwPowerCap   |=======================         |
    3411.297     1395     993.6       49    SwPowerCap   |=======================         |
    3462.102     1380     993.6       49    SwPowerCap   |======================          |
    3512.834     1380     993.1       49    SwPowerCap   |======================          |
    3563.654     1402     991.7       49    SwPowerCap   |=======================         |
    3614.514     1402     991.7       49    SwPowerCap   |=======================         |
    3665.338     1372     993.9       49    SwPowerCap   |======================          |
    3716.140     1372     993.9       49    SwPowerCap   |======================          |
Average Runtime: 374.278 us
Average Throughput: 1468.84 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3766.859 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3751 J (avg 995.9 W over window)
SM Clock: avg 1409.3 MHz sd 120.1 MHz min 1312 MHz max 1965 MHz
Power: avg 884.7 W min 246.711 W max 1021.49 W
Temp: avg 53.5 C min 39 C max 56 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.122     1965     247.1       39          none   |================================|
      52.006     1965     246.7       39          none   |================================|
     102.862     1965     246.7       39          none   |================================|
     153.808     1590     343.8       47          none   |==========================      |
     204.725     1590     343.8       47          none   |==========================      |
     255.603     1342     417.9       49    SwPowerCap   |======================          |
     306.523     1410     417.9       49    SwPowerCap   |=======================         |
     357.499     1410     496.5       51    SwPowerCap   |=======================         |
     408.356     1410     496.5       51    SwPowerCap   |=======================         |
     459.376     1410     576.4       52    SwPowerCap   |=======================         |
     510.255     1312     643.0       53    SwPowerCap   |=====================           |
     561.196     1312     643.0       53    SwPowerCap   |=====================           |
     612.131     1372     721.1       52    SwPowerCap   |======================          |
     663.077     1372     721.1       52    SwPowerCap   |======================          |
     713.968     1372     795.1       53    SwPowerCap   |======================          |
     764.831     1372     795.1       53    SwPowerCap   |======================          |
     815.721     1380     869.2       53    SwPowerCap   |======================          |
     866.567     1380     869.2       53    SwPowerCap   |======================          |
     917.390     1380     944.1       54    SwPowerCap   |======================          |
     968.238     1380     944.1       54    SwPowerCap   |======================          |
    1018.996     1380    1021.5       54    SwPowerCap   |======================          |
    1069.912     1380    1021.5       54    SwPowerCap   |======================          |
    1120.788     1380    1000.0       54    SwPowerCap   |======================          |
    1171.742     1380    1000.0       54    SwPowerCap   |======================          |
    1222.607     1372    1000.5       54    SwPowerCap   |======================          |
    1273.533     1372    1000.5       54    SwPowerCap   |======================          |
    1324.421     1380     996.0       54    SwPowerCap   |======================          |
    1375.321     1380     996.0       54    SwPowerCap   |======================          |
    1426.278     1380     991.4       54    SwPowerCap   |======================          |
    1477.194     1380     991.4       54    SwPowerCap   |======================          |
    1528.114     1372     988.6       54    SwPowerCap   |======================          |
    1578.973     1372     988.6       54    SwPowerCap   |======================          |
    1629.850     1380     993.8       54    SwPowerCap   |======================          |
    1680.748     1380     993.8       54    SwPowerCap   |======================          |
    1731.658     1380     994.5       55    SwPowerCap   |======================          |
    1782.510     1380     994.5       55    SwPowerCap   |======================          |
    1833.369     1380     994.9       55    SwPowerCap   |======================          |
    1884.155     1380     994.9       55    SwPowerCap   |======================          |
    1934.983     1380     994.0       55    SwPowerCap   |======================          |
    1985.886     1380     994.0       55    SwPowerCap   |======================          |
    2036.669     1380     991.0       55    SwPowerCap   |======================          |
    2087.600     1380     991.0       55    SwPowerCap   |======================          |
    2138.441     1387     991.6       55    SwPowerCap   |=======================         |
    2189.386     1387     991.6       55    SwPowerCap   |=======================         |
    2240.284     1380     991.7       55    SwPowerCap   |======================          |
    2291.173     1380     991.7       55    SwPowerCap   |======================          |
    2342.096     1387     992.0       55    SwPowerCap   |=======================         |
    2393.063     1387     992.0       55    SwPowerCap   |=======================         |
    2444.157     1380     992.4       55    SwPowerCap   |======================          |
    2495.066     1380     992.4       55    SwPowerCap   |======================          |
    2545.959     1380     992.6       55    SwPowerCap   |======================          |
    2596.886     1380     992.6       55    SwPowerCap   |======================          |
    2647.794     1380     992.3       55    SwPowerCap   |======================          |
    2698.721     1380     992.3       55    SwPowerCap   |======================          |
    2749.602     1380     992.2       55    SwPowerCap   |======================          |
    2800.508     1380     992.2       55    SwPowerCap   |======================          |
    2851.379     1380     992.0       55    SwPowerCap   |======================          |
    2902.195     1380     992.0       55    SwPowerCap   |======================          |
    2953.024     1380     992.0       55    SwPowerCap   |======================          |
    3003.844     1380     992.0       55    SwPowerCap   |======================          |
    3054.603     1387     993.0       55    SwPowerCap   |=======================         |
    3105.519     1387     993.0       55    SwPowerCap   |=======================         |
    3156.355     1387     992.8       55    SwPowerCap   |=======================         |
    3207.214     1387     992.8       55    SwPowerCap   |=======================         |
    3258.088     1387     992.8       55    SwPowerCap   |=======================         |
    3308.988     1387     992.8       55    SwPowerCap   |=======================         |
    3359.840     1387     992.7       56    SwPowerCap   |=======================         |
    3410.719     1387     992.9       56    SwPowerCap   |=======================         |
    3461.657     1387     992.9       56    SwPowerCap   |=======================         |
    3512.522     1380     992.3       56    SwPowerCap   |======================          |
    3563.397     1380     992.3       56    SwPowerCap   |======================          |
    3614.267     1387     992.8       56    SwPowerCap   |=======================         |
    3665.143     1387     992.8       56    SwPowerCap   |=======================         |
    3716.042     1387     993.4       56    SwPowerCap   |=======================         |
Average Runtime: 375.366 us
Average Throughput: 1464.58 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3862.906 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3828 J (avg 991.2 W over window)
SM Clock: avg 1271.8 MHz sd 124.2 MHz min 1222 MHz max 1965 MHz
Power: avg 886.0 W min 248.077 W max 1007.49 W
Temp: avg 50.5 C min 35 C max 52 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.152     1965     248.1       35          none   |================================|
      52.000     1822     279.7       43          none   |==============================  |
     102.747     1822     279.7       43          none   |==============================  |
     153.597     1365     366.9       46    SwPowerCap   |======================          |
     204.443     1365     366.9       46    SwPowerCap   |======================          |
     255.252     1297     442.8       47    SwPowerCap   |=====================           |
     306.003     1297     442.8       47    SwPowerCap   |=====================           |
     356.811     1297     519.3       48    SwPowerCap   |=====================           |
     407.515     1297     519.3       48    SwPowerCap   |=====================           |
     458.294     1245     598.1       49    SwPowerCap   |====================            |
     508.948     1245     598.1       49    SwPowerCap   |====================            |
     559.842     1222     669.1       49    SwPowerCap   |====================            |
     610.461     1222     669.1       49    SwPowerCap   |====================            |
     661.340     1230     740.5       49    SwPowerCap   |====================            |
     712.035     1230     740.5       49    SwPowerCap   |====================            |
     763.006     1245     816.1       50    SwPowerCap   |====================            |
     813.637     1245     816.1       50    SwPowerCap   |====================            |
     864.575     1252     875.0       50    SwPowerCap   |====================            |
     915.281     1252     875.0       50    SwPowerCap   |====================            |
     966.273     1252     962.8       50    SwPowerCap   |====================            |
    1016.957     1252     962.8       50    SwPowerCap   |====================            |
    1067.955     1252    1007.5       51    SwPowerCap   |====================            |
    1118.622     1252    1007.5       51    SwPowerCap   |====================            |
    1169.616     1245     996.4       51    SwPowerCap   |====================            |
    1220.382     1245     996.4       51    SwPowerCap   |====================            |
    1271.270     1237     995.5       51    SwPowerCap   |====================            |
    1321.948     1237     995.5       51    SwPowerCap   |====================            |
    1372.797     1245     991.3       51    SwPowerCap   |====================            |
    1423.507     1245     991.3       51    SwPowerCap   |====================            |
    1474.322     1237     988.6       51    SwPowerCap   |====================            |
    1525.042     1237     988.6       51    SwPowerCap   |====================            |
    1576.009     1245     990.9       51    SwPowerCap   |====================            |
    1626.694     1245     990.9       51    SwPowerCap   |====================            |
    1677.593     1245     993.5       51    SwPowerCap   |====================            |
    1728.280     1245     993.5       51    SwPowerCap   |====================            |
    1779.237     1245     993.7       51    SwPowerCap   |====================            |
    1829.950     1245     993.7       51    SwPowerCap   |====================            |
    1880.946     1237     992.3       51    SwPowerCap   |====================            |
    1931.629     1237     992.3       51    SwPowerCap   |====================            |
    1982.594     1237     990.9       51    SwPowerCap   |====================            |
    2033.254     1237     990.9       51    SwPowerCap   |====================            |
    2084.216     1237     988.4       51    SwPowerCap   |====================            |
    2134.910     1237     988.4       51    SwPowerCap   |====================            |
    2185.843     1245     989.2       52    SwPowerCap   |====================            |
    2236.556     1245     989.2       52    SwPowerCap   |====================            |
    2287.486     1237     989.5       52    SwPowerCap   |====================            |
    2338.182     1237     989.5       52    SwPowerCap   |====================            |
    2389.030     1237     989.7       52    SwPowerCap   |====================            |
    2439.711     1237     989.7       52    SwPowerCap   |====================            |
    2490.515     1237     990.1       52    SwPowerCap   |====================            |
    2541.194     1237     990.1       52    SwPowerCap   |====================            |
    2592.141     1245     990.5       52    SwPowerCap   |====================            |
    2642.835     1245     990.5       52    SwPowerCap   |====================            |
    2693.760     1245     989.7       52    SwPowerCap   |====================            |
    2744.449     1245     989.7       52    SwPowerCap   |====================            |
    2795.385     1237     990.3       52    SwPowerCap   |====================            |
    2846.076     1237     990.3       52    SwPowerCap   |====================            |
    2897.012     1237     989.7       52    SwPowerCap   |====================            |
    2947.714     1237     989.7       52    SwPowerCap   |====================            |
    2998.670     1237     990.0       52    SwPowerCap   |====================            |
    3049.419     1245     990.0       52    SwPowerCap   |====================            |
    3100.376     1245     990.8       52    SwPowerCap   |====================            |
    3151.068     1245     992.0       52    SwPowerCap   |====================            |
    3202.035     1245     992.0       52    SwPowerCap   |====================            |
    3253.737     1237     990.9       52    SwPowerCap   |====================            |
    3304.537     1237     990.9       52    SwPowerCap   |====================            |
    3355.172     1245     992.1       52    SwPowerCap   |====================            |
    3405.945     1245     992.1       52    SwPowerCap   |====================            |
    3456.578     1237     992.0       52    SwPowerCap   |====================            |
    3507.334     1237     992.0       52    SwPowerCap   |====================            |
    3558.120     1237     991.9       52    SwPowerCap   |====================            |
    3608.949     1237     991.9       52    SwPowerCap   |====================            |
    3659.671     1237     991.3       52    SwPowerCap   |====================            |
    3710.486     1237     991.3       52    SwPowerCap   |====================            |
    3761.304     1237     990.4       52    SwPowerCap   |====================            |
    3812.071     1237     990.4       52    SwPowerCap   |====================            |
Average Runtime: 387.941 us
Average Throughput: 1417.11 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3767.064 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3758 J (avg 997.7 W over window)
SM Clock: avg 1385.9 MHz sd 98.2 MHz min 1350 MHz max 1965 MHz
Power: avg 883.4 W min 264.31 W max 1007.02 W
Temp: avg 62.3 C min 48 C max 64 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.137     1965     264.3       48          none   |================================|
      51.990     1965     264.3       48          none   |================================|
     102.742     1417     328.4       56    SwPowerCap   |=======================         |
     153.624     1417     328.4       56    SwPowerCap   |=======================         |
     204.356     1417     411.8       58    SwPowerCap   |=======================         |
     255.241     1417     411.8       58    SwPowerCap   |=======================         |
     306.001     1402     481.3       60    SwPowerCap   |=======================         |
     356.971     1402     481.3       60    SwPowerCap   |=======================         |
     407.737     1417     556.7       61    SwPowerCap   |=======================         |
     461.752     1417     556.7       61    SwPowerCap   |=======================         |
     512.494     1380     632.0       61    SwPowerCap   |======================          |
     563.510     1380     632.0       61    SwPowerCap   |======================          |
     614.237     1357     691.7       61    SwPowerCap   |======================          |
     665.295     1357     691.7       61    SwPowerCap   |======================          |
     716.059     1365     773.2       62    SwPowerCap   |======================          |
     767.113     1365     773.2       62    SwPowerCap   |======================          |
     817.869     1372     832.6       62    SwPowerCap   |======================          |
     868.909     1372     832.6       62    SwPowerCap   |======================          |
     919.693     1372     917.7       62    SwPowerCap   |======================          |
     970.673     1372     917.7       62    SwPowerCap   |======================          |
    1021.443     1365     990.3       62    SwPowerCap   |======================          |
    1072.407     1365     990.3       62    SwPowerCap   |======================          |
    1123.113     1380    1007.0       63    SwPowerCap   |======================          |
    1174.051     1380    1007.0       63    SwPowerCap   |======================          |
    1224.808     1357     996.4       63    SwPowerCap   |======================          |
    1275.742     1372     996.4       63    SwPowerCap   |======================          |
    1326.486     1372     996.6       63    SwPowerCap   |======================          |
    1377.503     1365     996.6       63    SwPowerCap   |======================          |
    1428.235     1365     993.0       63    SwPowerCap   |======================          |
    1479.258     1350     990.0       63    SwPowerCap   |======================          |
    1530.015     1350     990.0       63    SwPowerCap   |======================          |
    1580.188     1350     991.2       63    SwPowerCap   |======================          |
    1630.950     1350     991.2       63    SwPowerCap   |======================          |
    1682.021     1365     992.1       63    SwPowerCap   |======================          |
    1732.793     1365     992.1       63    SwPowerCap   |======================          |
    1783.842     1350     993.6       63    SwPowerCap   |======================          |
    1834.614     1350     993.6       63    SwPowerCap   |======================          |
    1885.620     1350     992.6       63    SwPowerCap   |======================          |
    1936.362     1350     992.6       63    SwPowerCap   |======================          |
    1987.384     1365     992.7       63    SwPowerCap   |======================          |
    2038.167     1365     992.7       63    SwPowerCap   |======================          |
    2089.081     1350     991.4       63    SwPowerCap   |======================          |
    2139.834     1350     991.4       63    SwPowerCap   |======================          |
    2190.782     1372     991.3       63    SwPowerCap   |======================          |
    2241.554     1372     991.3       63    SwPowerCap   |======================          |
    2292.518     1372     990.4       63    SwPowerCap   |======================          |
    2343.239     1372     990.4       63    SwPowerCap   |======================          |
    2394.242     1365     990.7       63    SwPowerCap   |======================          |
    2445.009     1365     990.7       63    SwPowerCap   |======================          |
    2496.019     1350     991.4       64    SwPowerCap   |======================          |
    2546.816     1350     991.4       64    SwPowerCap   |======================          |
    2596.902     1365     990.5       64    SwPowerCap   |======================          |
    2647.668     1365     990.5       64    SwPowerCap   |======================          |
    2698.665     1350     990.7       64    SwPowerCap   |======================          |
    2749.423     1350     990.7       64    SwPowerCap   |======================          |
    2800.477     1365     989.8       64    SwPowerCap   |======================          |
    2851.236     1365     989.8       64    SwPowerCap   |======================          |
    2902.256     1365     990.5       64    SwPowerCap   |======================          |
    2953.046     1365     990.5       64    SwPowerCap   |======================          |
    3004.066     1365     990.5       64    SwPowerCap   |======================          |
    3054.825     1365     990.5       64    SwPowerCap   |======================          |
    3105.776     1380     991.8       64    SwPowerCap   |======================          |
    3156.540     1380     991.8       64    SwPowerCap   |======================          |
    3207.485     1372     992.1       64    SwPowerCap   |======================          |
    3258.238     1372     992.1       64    SwPowerCap   |======================          |
    3309.170     1350     992.4       64    SwPowerCap   |======================          |
    3359.913     1350     992.4       64    SwPowerCap   |======================          |
    3410.891     1380     992.5       64    SwPowerCap   |======================          |
    3461.612     1380     992.5       64    SwPowerCap   |======================          |
    3512.649     1372     992.5       64    SwPowerCap   |======================          |
    3563.537     1372     992.5       64    SwPowerCap   |======================          |
    3614.572     1365     993.3       64    SwPowerCap   |======================          |
    3665.333     1365     993.3       64    SwPowerCap   |======================          |
    3716.365     1372     993.5       64    SwPowerCap   |======================          |
Average Runtime: 377.206 us
Average Throughput: 1457.44 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 3816.376 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3766 J (avg 986.9 W over window)
SM Clock: avg 1372.6 MHz sd 123.1 MHz min 1245 MHz max 1965 MHz
Power: avg 892.4 W min 263.378 W max 1019.06 W
Temp: avg 64.5 C min 50 C max 66 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.093     1965     263.4       50          none   |================================|
      51.848     1965     306.6       54          none   |================================|
     102.781     1965     306.6       54          none   |================================|
     153.708     1387     390.0       60          none   |=======================         |
     204.605     1387     390.0       60          none   |=======================         |
     255.504     1380     450.3       61    SwPowerCap   |======================          |
     306.409     1380     450.3       61    SwPowerCap   |======================          |
     357.342     1387     541.5       62    SwPowerCap   |=======================         |
     408.219     1387     541.5       62    SwPowerCap   |=======================         |
     459.093     1395     606.6       64    SwPowerCap   |=======================         |
     509.958     1395     606.6       64    SwPowerCap   |=======================         |
     561.038     1245     680.2       63    SwPowerCap   |====================            |
     611.892     1245     680.2       63    SwPowerCap   |====================            |
     662.835     1342     752.9       64    SwPowerCap   |======================          |
     713.655     1342     752.9       64    SwPowerCap   |======================          |
     764.580     1342     834.9       64    SwPowerCap   |======================          |
     815.428     1342     834.9       64    SwPowerCap   |======================          |
     866.267     1342     907.1       64    SwPowerCap   |======================          |
     917.142     1342     907.1       64    SwPowerCap   |======================          |
     967.931     1365     981.8       65    SwPowerCap   |======================          |
    1018.846     1365     981.8       65    SwPowerCap   |======================          |
    1069.704     1365    1019.1       65    SwPowerCap   |======================          |
    1120.633     1365    1019.1       65    SwPowerCap   |======================          |
    1171.553     1342    1001.2       65    SwPowerCap   |======================          |
    1222.451     1342    1001.2       65    SwPowerCap   |======================          |
    1273.369     1350    1001.2       65    SwPowerCap   |======================          |
    1324.278     1350    1001.2       65    SwPowerCap   |======================          |
    1375.164     1350     995.6       65    SwPowerCap   |======================          |
    1426.066     1350     995.6       65    SwPowerCap   |======================          |
    1476.828     1342     989.9       65    SwPowerCap   |======================          |
    1527.852     1342     989.9       65    SwPowerCap   |======================          |
    1578.772     1357     989.1       65    SwPowerCap   |======================          |
    1629.768     1357     989.1       65    SwPowerCap   |======================          |
    1680.544     1357     992.7       65    SwPowerCap   |======================          |
    1731.515     1357     992.7       65    SwPowerCap   |======================          |
    1782.281     1357     993.0       65    SwPowerCap   |======================          |
    1833.162     1357     993.0       65    SwPowerCap   |======================          |
    1883.925     1342     993.6       65    SwPowerCap   |======================          |
    1934.844     1342     993.6       65    SwPowerCap   |======================          |
    1985.604     1357     993.0       66    SwPowerCap   |======================          |
    2036.585     1357     993.0       66    SwPowerCap   |======================          |
    2087.335     1342     992.9       65    SwPowerCap   |======================          |
    2138.373     1342     992.9       65    SwPowerCap   |======================          |
    2189.152     1350     993.8       66    SwPowerCap   |======================          |
    2239.205     1350     993.8       66    SwPowerCap   |======================          |
    2289.956     1342     993.1       66    SwPowerCap   |======================          |
    2341.000     1342     993.1       66    SwPowerCap   |======================          |
    2391.772     1350     993.6       66    SwPowerCap   |======================          |
    2442.840     1350     993.6       66    SwPowerCap   |======================          |
    2493.547     1327     993.9       66    SwPowerCap   |======================          |
    2544.634     1327     993.9       66    SwPowerCap   |======================          |
    2595.372     1342     995.0       66    SwPowerCap   |======================          |
    2646.361     1342     995.0       66    SwPowerCap   |======================          |
    2697.084     1327     994.9       66    SwPowerCap   |======================          |
    2747.970     1327     994.9       66    SwPowerCap   |======================          |
    2798.708     1357     995.8       66    SwPowerCap   |======================          |
    2849.646     1357     995.8       66    SwPowerCap   |======================          |
    2900.402     1357     996.1       66    SwPowerCap   |======================          |
    2951.355     1350     996.1       66    SwPowerCap   |======================          |
    3002.087     1350     995.8       66    SwPowerCap   |======================          |
    3053.106     1335     995.8       66    SwPowerCap   |======================          |
    3103.894     1335     996.1       66    SwPowerCap   |======================          |
    3154.975     1342     995.5       66    SwPowerCap   |======================          |
    3205.707     1342     995.5       66    SwPowerCap   |======================          |
    3256.707     1335     995.9       66    SwPowerCap   |======================          |
    3307.491     1335     995.9       66    SwPowerCap   |======================          |
    3358.394     1342     995.2       66    SwPowerCap   |======================          |
    3409.248     1342     995.2       66    SwPowerCap   |======================          |
    3460.189     1327     995.0       66    SwPowerCap   |======================          |
    3511.078     1327     995.0       66    SwPowerCap   |======================          |
    3562.096     1350     994.7       66    SwPowerCap   |======================          |
    3612.922     1350     994.7       66    SwPowerCap   |======================          |
    3663.858     1350     995.1       66    SwPowerCap   |======================          |
    3714.652     1350     995.1       66    SwPowerCap   |======================          |
    3765.570     1350     995.1       66    SwPowerCap   |======================          |
Average Runtime: 379.469 us
Average Throughput: 1448.75 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 3864.691 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3837 J (avg 993.1 W over window)
SM Clock: avg 1378.9 MHz sd 119.5 MHz min 1320 MHz max 1965 MHz
Power: avg 888.8 W min 244.58 W max 1010.64 W
Temp: avg 47.2 C min 32 C max 49 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.102     1965     244.6       32          none   |================================|
      51.232     1965     282.4       41          none   |================================|
     101.994     1965     282.4       41          none   |================================|
     153.095     1327     371.5       42          none   |======================          |
     203.875     1327     371.5       42          none   |======================          |
     254.918     1395     447.0       44    SwPowerCap   |=======================         |
     305.698     1395     447.0       44    SwPowerCap   |=======================         |
     355.738     1387     510.3       45    SwPowerCap   |=======================         |
     406.689     1387     510.3       45    SwPowerCap   |=======================         |
     457.764     1342     603.6       45    SwPowerCap   |======================          |
     508.515     1342     603.6       45    SwPowerCap   |======================          |
     559.610     1320     671.4       45    SwPowerCap   |=====================           |
     610.370     1320     671.4       45    SwPowerCap   |=====================           |
     661.397     1357     747.8       46    SwPowerCap   |======================          |
     712.176     1357     747.8       46    SwPowerCap   |======================          |
     763.117     1357     806.4       47    SwPowerCap   |======================          |
     813.875     1357     806.4       47    SwPowerCap   |======================          |
     864.676     1357     898.9       47    SwPowerCap   |======================          |
     915.450     1357     898.9       47    SwPowerCap   |======================          |
     966.398     1357     971.9       47    SwPowerCap   |======================          |
    1017.133     1357     971.9       47    SwPowerCap   |======================          |
    1067.175     1365    1010.6       47    SwPowerCap   |======================          |
    1117.962     1365    1010.6       47    SwPowerCap   |======================          |
    1169.079     1350     997.2       47    SwPowerCap   |======================          |
    1219.860     1350     997.2       47    SwPowerCap   |======================          |
    1270.912     1365     997.0       48    SwPowerCap   |======================          |
    1321.681     1365     997.0       48    SwPowerCap   |======================          |
    1371.726     1350     994.1       48    SwPowerCap   |======================          |
    1422.625     1350     994.1       48    SwPowerCap   |======================          |
    1473.588     1350     991.4       48    SwPowerCap   |======================          |
    1524.341     1350     991.4       48    SwPowerCap   |======================          |
    1575.424     1357     994.9       48    SwPowerCap   |======================          |
    1626.194     1357     994.9       48    SwPowerCap   |======================          |
    1677.271     1357     995.1       48    SwPowerCap   |======================          |
    1728.053     1357     995.1       48    SwPowerCap   |======================          |
    1778.991     1350     994.7       48    SwPowerCap   |======================          |
    1829.762     1350     994.7       48    SwPowerCap   |======================          |
    1880.530     1350     994.8       48    SwPowerCap   |======================          |
    1931.290     1350     994.8       48    SwPowerCap   |======================          |
    1982.205     1350     993.8       48    SwPowerCap   |======================          |
    2032.989     1350     993.8       48    SwPowerCap   |======================          |
    2084.068     1350     993.7       48    SwPowerCap   |======================          |
    2134.826     1350     993.7       48    SwPowerCap   |======================          |
    2185.886     1350     993.7       48    SwPowerCap   |======================          |
    2236.616     1350     993.7       48    SwPowerCap   |======================          |
    2287.630     1365     994.0       48    SwPowerCap   |======================          |
    2338.372     1365     994.0       48    SwPowerCap   |======================          |
    2389.454     1350     993.5       48    SwPowerCap   |======================          |
    2440.317     1350     993.5       48    SwPowerCap   |======================          |
    2491.319     1365     993.1       49    SwPowerCap   |======================          |
    2542.097     1365     993.1       49    SwPowerCap   |======================          |
    2592.998     1350     993.0       48    SwPowerCap   |======================          |
    2643.834     1350     993.0       48    SwPowerCap   |======================          |
    2694.764     1350     993.2       49    SwPowerCap   |======================          |
    2745.595     1350     993.2       49    SwPowerCap   |======================          |
    2796.414     1350     993.0       49    SwPowerCap   |======================          |
    2847.205     1357     993.0       49    SwPowerCap   |======================          |
    2897.995     1357     992.6       49    SwPowerCap   |======================          |
    2948.842     1350     992.6       49    SwPowerCap   |======================          |
    2999.703     1350     992.8       49    SwPowerCap   |======================          |
    3050.615     1357     993.0       49    SwPowerCap   |======================          |
    3101.507     1357     993.0       49    SwPowerCap   |======================          |
    3152.428     1357     993.3       49    SwPowerCap   |======================          |
    3203.310     1357     993.3       49    SwPowerCap   |======================          |
    3254.195     1350     993.1       49    SwPowerCap   |======================          |
    3305.121     1350     993.1       49    SwPowerCap   |======================          |
    3356.046     1350     992.9       49    SwPowerCap   |======================          |
    3407.121     1350     992.9       49    SwPowerCap   |======================          |
    3458.048     1350     992.6       49    SwPowerCap   |======================          |
    3508.880     1350     992.6       49    SwPowerCap   |======================          |
    3559.787     1365     992.4       49    SwPowerCap   |======================          |
    3610.608     1365     992.4       49    SwPowerCap   |======================          |
    3661.596     1350     992.4       49    SwPowerCap   |======================          |
    3712.364     1350     992.4       49    SwPowerCap   |======================          |
    3763.271     1365     992.1       49    SwPowerCap   |======================          |
    3813.997     1365     992.1       49    SwPowerCap   |======================          |
Average Runtime: 383.016 us
Average Throughput: 1435.33 TFLOP/s
```

</details>

### 8192x4096x16384

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 4096 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 4018.920 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3952 J (avg 983.5 W over window)
SM Clock: avg 1262.8 MHz sd 129.4 MHz min 1102 MHz max 1965 MHz
Power: avg 890.0 W min 252.976 W max 1004.07 W
Temp: avg 58.0 C min 45 C max 61 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.116     1965     253.0       45          none   |================================|
      52.016     1965     253.0       45          none   |================================|
     102.919     1365     317.4       47          none   |======================          |
     153.794     1365     317.4       47          none   |======================          |
     204.705     1170     404.3       54    SwPowerCap   |===================             |
     255.532     1170     404.3       54    SwPowerCap   |===================             |
     306.419     1305     470.9       55    SwPowerCap   |=====================           |
     357.354     1305     470.9       55    SwPowerCap   |=====================           |
     408.269     1305     558.7       56    SwPowerCap   |=====================           |
     458.976     1305     558.7       56    SwPowerCap   |=====================           |
     509.848     1305     630.3       57    SwPowerCap   |=====================           |
     560.658     1305     630.3       57    SwPowerCap   |=====================           |
     611.517     1162     706.6       57    SwPowerCap   |===================             |
     662.381     1162     706.6       57    SwPowerCap   |===================             |
     713.166     1200     787.7       57    SwPowerCap   |====================            |
     764.040     1200     787.7       57    SwPowerCap   |====================            |
     814.872     1237     850.1       57    SwPowerCap   |====================            |
     865.762     1237     850.1       57    SwPowerCap   |====================            |
     916.640     1230     921.6       58    SwPowerCap   |====================            |
     967.597     1230     921.6       58    SwPowerCap   |====================            |
    1018.492     1237     981.8       58    SwPowerCap   |====================            |
    1069.378     1237     981.8       58    SwPowerCap   |====================            |
    1120.272     1170    1004.1       58    SwPowerCap   |===================             |
    1171.143     1170    1004.1       58    SwPowerCap   |===================             |
    1222.009     1177     999.7       58    SwPowerCap   |===================             |
    1272.880     1177     999.7       58    SwPowerCap   |===================             |
    1323.765     1230     994.1       58    SwPowerCap   |====================            |
    1374.638     1230     994.1       58    SwPowerCap   |====================            |
    1425.498     1230     994.1       59    SwPowerCap   |====================            |
    1476.254     1230     994.1       59    SwPowerCap   |====================            |
    1527.141     1275     987.8       59    SwPowerCap   |=====================           |
    1577.971     1275     987.8       59    SwPowerCap   |=====================           |
    1628.790     1222     990.0       59    SwPowerCap   |====================            |
    1679.662     1222     990.0       59    SwPowerCap   |====================            |
    1730.416     1192     993.1       59    SwPowerCap   |===================             |
    1781.301     1192     993.1       59    SwPowerCap   |===================             |
    1832.118     1222     993.3       59    SwPowerCap   |====================            |
    1883.004     1222     993.3       59    SwPowerCap   |====================            |
    1933.926     1162     991.4       59    SwPowerCap   |===================             |
    1984.793     1162     991.4       59    SwPowerCap   |===================             |
    2035.656     1297     989.8       59    SwPowerCap   |=====================           |
    2086.555     1252     989.8       59    SwPowerCap   |====================            |
    2137.406     1252     989.7       59    SwPowerCap   |====================            |
    2188.286     1252     989.7       59    SwPowerCap   |====================            |
    2239.160     1312     990.7       59    SwPowerCap   |=====================           |
    2290.038     1327     990.7       59    SwPowerCap   |======================          |
    2341.059     1327     993.6       60    SwPowerCap   |======================          |
    2391.861     1140     990.3       60    SwPowerCap   |===================             |
    2442.727     1140     990.3       60    SwPowerCap   |===================             |
    2493.487     1230     994.8       59    SwPowerCap   |====================            |
    2544.363     1230     994.8       59    SwPowerCap   |====================            |
    2595.156     1320     989.7       59    SwPowerCap   |=====================           |
    2645.969     1320     989.7       59    SwPowerCap   |=====================           |
    2696.847     1275     990.3       60    SwPowerCap   |=====================           |
    2747.603     1275     990.3       60    SwPowerCap   |=====================           |
    2798.468     1290     989.6       59    SwPowerCap   |=====================           |
    2849.286     1290     989.6       59    SwPowerCap   |=====================           |
    2900.157     1200     989.3       60    SwPowerCap   |====================            |
    2951.055     1200     989.3       60    SwPowerCap   |====================            |
    3001.914     1305     993.6       60    SwPowerCap   |=====================           |
    3052.855     1305     993.6       60    SwPowerCap   |=====================           |
    3103.720     1275     993.3       60    SwPowerCap   |=====================           |
    3154.581     1275     993.3       60    SwPowerCap   |=====================           |
    3205.422     1275     991.8       60    SwPowerCap   |=====================           |
    3256.274     1275     991.8       60    SwPowerCap   |=====================           |
    3307.154     1245     990.8       60    SwPowerCap   |====================            |
    3358.132     1245     990.8       60    SwPowerCap   |====================            |
    3408.910     1162     988.5       60    SwPowerCap   |===================             |
    3459.791     1162     988.5       60    SwPowerCap   |===================             |
    3510.573     1335     990.0       59    SwPowerCap   |======================          |
    3561.462     1335     990.0       59    SwPowerCap   |======================          |
    3612.310     1185     995.4       60    SwPowerCap   |===================             |
    3663.107     1185     995.4       60    SwPowerCap   |===================             |
    3713.965     1102     988.2       59    SwPowerCap   |==================              |
    3764.723     1102     988.2       59    SwPowerCap   |==================              |
    3815.578     1320     986.2       60    SwPowerCap   |=====================           |
    3866.342     1320     986.2       60    SwPowerCap   |=====================           |
    3917.227     1350     994.8       61    SwPowerCap   |======================          |
    3967.914     1350     994.8       61    SwPowerCap   |======================          |
Average Runtime: 801.93 us
Average Throughput: 1371.08 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 4043.669 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3981 J (avg 984.6 W over window)
SM Clock: avg 1192.1 MHz sd 137.5 MHz min 1080 MHz max 1965 MHz
Power: avg 891.3 W min 260.898 W max 1007.03 W
Temp: avg 51.7 C min 38 C max 54 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.182     1965     260.9       38          none   |================================|
      51.864     1965     260.9       38          none   |================================|
     102.911     1462     296.3       38          none   |========================        |
     153.658     1462     296.3       38          none   |========================        |
     204.668     1177     377.6       47    SwPowerCap   |===================             |
     255.413     1177     377.6       47    SwPowerCap   |===================             |
     306.418     1222     456.0       48    SwPowerCap   |====================            |
     357.166     1222     456.0       48    SwPowerCap   |====================            |
     408.218     1237     531.8       49    SwPowerCap   |====================            |
     458.960     1237     531.8       49    SwPowerCap   |====================            |
     510.001     1290     610.2       50    SwPowerCap   |=====================           |
     560.718     1080     610.2       50    SwPowerCap   |==================              |
     611.730     1080     683.5       51    SwPowerCap   |==================              |
     662.420     1140     756.7       51    SwPowerCap   |===================             |
     713.447     1140     756.7       50    SwPowerCap   |===================             |
     764.223     1140     839.0       51    SwPowerCap   |===================             |
     815.208     1140     839.0       51    SwPowerCap   |===================             |
     865.941     1170     895.5       51    SwPowerCap   |===================             |
     916.752     1170     895.5       51    SwPowerCap   |===================             |
     967.480     1170     985.1       52    SwPowerCap   |===================             |
    1018.296     1170     985.1       52    SwPowerCap   |===================             |
    1069.199     1192    1007.0       52    SwPowerCap   |===================             |
    1120.126     1192    1007.0       52    SwPowerCap   |===================             |
    1170.860     1125    1004.1       52    SwPowerCap   |==================              |
    1221.863     1125    1004.1       52    SwPowerCap   |==================              |
    1272.601     1200    1001.1       52    SwPowerCap   |====================            |
    1326.599     1200    1001.1       52    SwPowerCap   |====================            |
    1379.473     1155     993.8       52    SwPowerCap   |===================             |
    1435.604     1155     993.8       52    SwPowerCap   |===================             |
    1490.477     1170     991.1       53    SwPowerCap   |===================             |
    1541.354     1170     991.1       53    SwPowerCap   |===================             |
    1592.228     1140     988.6       52    SwPowerCap   |===================             |
    1643.115     1140     988.6       52    SwPowerCap   |===================             |
    1693.995     1177     994.1       53    SwPowerCap   |===================             |
    1744.843     1177     994.1       53    SwPowerCap   |===================             |
    1795.693     1170     993.1       52    SwPowerCap   |===================             |
    1846.543     1170     993.1       52    SwPowerCap   |===================             |
    1897.310     1222     995.9       53    SwPowerCap   |====================            |
    1948.092     1222     995.9       53    SwPowerCap   |====================            |
    1998.933     1147     995.3       53    SwPowerCap   |===================             |
    2049.690     1147     995.3       53    SwPowerCap   |===================             |
    2100.678     1132     994.3       53    SwPowerCap   |==================              |
    2151.479     1132     994.3       53    SwPowerCap   |==================              |
    2202.361     1140     993.0       53    SwPowerCap   |===================             |
    2253.159     1140     993.0       53    SwPowerCap   |===================             |
    2304.038     1155     993.4       53    SwPowerCap   |===================             |
    2354.788     1155     993.4       53    SwPowerCap   |===================             |
    2406.796     1155     995.3       53    SwPowerCap   |===================             |
    2457.537     1155     995.3       53    SwPowerCap   |===================             |
    2508.579     1237     990.8       53    SwPowerCap   |====================            |
    2559.325     1237     990.8       53    SwPowerCap   |====================            |
    2620.429     1222     993.9       53    SwPowerCap   |====================            |
    2672.190     1155     994.3       54    SwPowerCap   |===================             |
    2723.149     1155     994.3       54    SwPowerCap   |===================             |
    2773.883     1170     997.3       54    SwPowerCap   |===================             |
    2824.729     1170     997.3       54    SwPowerCap   |===================             |
    2875.438     1132     997.0       53    SwPowerCap   |==================              |
    2926.223     1132     997.0       53    SwPowerCap   |==================              |
    2976.922     1155     995.4       53    SwPowerCap   |===================             |
    3027.700     1155     995.4       53    SwPowerCap   |===================             |
    3078.502     1177     995.9       53    SwPowerCap   |===================             |
    3129.359     1177     995.9       53    SwPowerCap   |===================             |
    3180.062     1110     994.2       54    SwPowerCap   |==================              |
    3230.985     1110     994.2       54    SwPowerCap   |==================              |
    3281.669     1140     994.3       54    SwPowerCap   |===================             |
    3332.605     1140     994.3       54    SwPowerCap   |===================             |
    3383.320     1170     993.1       53    SwPowerCap   |===================             |
    3434.247     1170     993.1       53    SwPowerCap   |===================             |
    3484.906     1155     995.3       54    SwPowerCap   |===================             |
    3535.875     1155     995.3       54    SwPowerCap   |===================             |
    3586.555     1155     994.1       54    SwPowerCap   |===================             |
    3637.480     1155     994.1       54    SwPowerCap   |===================             |
    3688.162     1155     993.7       54    SwPowerCap   |===================             |
    3739.109     1155     993.7       54    SwPowerCap   |===================             |
    3789.782     1155     993.4       54    SwPowerCap   |===================             |
    3840.682     1155     993.4       54    SwPowerCap   |===================             |
    3891.365     1147     994.1       54    SwPowerCap   |===================             |
    3942.155     1147     994.1       54    SwPowerCap   |===================             |
    3992.913     1155     994.1       54    SwPowerCap   |===================             |
Average Runtime: 810.341 us
Average Throughput: 1356.85 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 4015.309 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3930 J (avg 978.9 W over window)
SM Clock: avg 1313.1 MHz sd 154.5 MHz min 1177 MHz max 1965 MHz
Power: avg 888.5 W min 267.049 W max 1003.55 W
Temp: avg 64.1 C min 51 C max 66 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.201     1965     267.0       51          none   |================================|
      51.471     1965     267.0       51          none   |================================|
     102.311     1965     325.9       51          none   |================================|
     153.175     1965     325.9       51          none   |================================|
     204.051     1297     404.3       60    SwPowerCap   |=====================           |
     254.886     1297     404.3       60    SwPowerCap   |=====================           |
     305.728     1342     479.6       61    SwPowerCap   |======================          |
     356.768     1342     479.6       61    SwPowerCap   |======================          |
     407.569     1290     549.3       62    SwPowerCap   |=====================           |
     458.349     1290     549.3       62    SwPowerCap   |=====================           |
     509.113     1312     633.7       63    SwPowerCap   |=====================           |
     559.871     1312     633.7       63    SwPowerCap   |=====================           |
     610.643     1177     700.1       63    SwPowerCap   |===================             |
     661.416     1177     700.1       63    SwPowerCap   |===================             |
     712.248     1282     767.7       63    SwPowerCap   |=====================           |
     763.042     1282     767.7       63    SwPowerCap   |=====================           |
     813.867     1267     838.4       63    SwPowerCap   |=====================           |
     864.674     1267     838.4       63    SwPowerCap   |=====================           |
     915.525     1252     915.7       65    SwPowerCap   |====================            |
     966.286     1252     915.7       65    SwPowerCap   |====================            |
    1017.115     1267     985.5       64    SwPowerCap   |=====================           |
    1067.944     1267     985.5       64    SwPowerCap   |=====================           |
    1118.772     1282    1003.6       65    SwPowerCap   |=====================           |
    1169.598     1282    1003.6       65    SwPowerCap   |=====================           |
    1220.414     1335     996.0       65    SwPowerCap   |======================          |
    1271.234     1335     996.0       65    SwPowerCap   |======================          |
    1322.043     1245     993.0       65    SwPowerCap   |====================            |
    1373.052     1252     993.0       65    SwPowerCap   |====================            |
    1423.831     1252     990.5       65    SwPowerCap   |====================            |
    1474.650     1260     990.5       65    SwPowerCap   |=====================           |
    1525.397     1260     987.9       65    SwPowerCap   |=====================           |
    1576.141     1252     989.9       65    SwPowerCap   |====================            |
    1626.907     1252     989.9       65    SwPowerCap   |====================            |
    1677.667     1267     994.8       65    SwPowerCap   |=====================           |
    1728.548     1267     994.8       65    SwPowerCap   |=====================           |
    1779.383     1275     997.3       65    SwPowerCap   |=====================           |
    1830.282     1275     997.3       65    SwPowerCap   |=====================           |
    1881.104     1282     990.0       65    SwPowerCap   |=====================           |
    1931.941     1282     990.0       65    SwPowerCap   |=====================           |
    1982.805     1282     992.1       65    SwPowerCap   |=====================           |
    2033.726     1282     992.1       65    SwPowerCap   |=====================           |
    2084.558     1245     991.2       65    SwPowerCap   |====================            |
    2135.400     1245     991.2       65    SwPowerCap   |====================            |
    2186.265     1320     992.6       65    SwPowerCap   |=====================           |
    2237.117     1320     992.6       65    SwPowerCap   |=====================           |
    2287.977     1252     994.2       66    SwPowerCap   |====================            |
    2338.851     1252     994.2       66    SwPowerCap   |====================            |
    2389.706     1245     993.2       66    SwPowerCap   |====================            |
    2440.477     1245     993.2       66    SwPowerCap   |====================            |
    2491.288     1320     991.3       65    SwPowerCap   |=====================           |
    2543.045     1320     991.3       65    SwPowerCap   |=====================           |
    2593.757     1245     989.2       65    SwPowerCap   |====================            |
    2644.600     1245     989.2       65    SwPowerCap   |====================            |
    2695.272     1252     990.2       66    SwPowerCap   |====================            |
    2746.182     1252     990.2       66    SwPowerCap   |====================            |
    2796.849     1327     987.8       65    SwPowerCap   |======================          |
    2847.752     1327     987.8       65    SwPowerCap   |======================          |
    2898.379     1275     990.2       66    SwPowerCap   |=====================           |
    2949.282     1275     990.2       66    SwPowerCap   |=====================           |
    2999.920     1245     989.5       66    SwPowerCap   |====================            |
    3050.866     1245     989.5       66    SwPowerCap   |====================            |
    3101.449     1342     987.8       65    SwPowerCap   |======================          |
    3152.387     1342     987.8       65    SwPowerCap   |======================          |
    3203.056     1260     991.1       66    SwPowerCap   |=====================           |
    3253.973     1260     991.1       66    SwPowerCap   |=====================           |
    3304.627     1237     982.0       65    SwPowerCap   |====================            |
    3355.728     1237     982.0       65    SwPowerCap   |====================            |
    3406.380     1305     983.0       66    SwPowerCap   |=====================           |
    3457.242     1305     983.0       66    SwPowerCap   |=====================           |
    3507.932     1320     986.1       66    SwPowerCap   |=====================           |
    3558.657     1320     986.1       66    SwPowerCap   |=====================           |
    3609.412     1245     985.8       66    SwPowerCap   |====================            |
    3660.058     1245     985.8       66    SwPowerCap   |====================            |
    3710.844     1320     985.6       66    SwPowerCap   |=====================           |
    3761.594     1320     985.6       66    SwPowerCap   |=====================           |
    3812.429     1267     988.6       66    SwPowerCap   |=====================           |
    3863.206     1267     988.6       66    SwPowerCap   |=====================           |
    3914.008     1320     987.6       66    SwPowerCap   |=====================           |
    3964.788     1320     987.6       66    SwPowerCap   |=====================           |
Average Runtime: 798.53 us
Average Throughput: 1376.92 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 4007.216 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3945 J (avg 984.6 W over window)
SM Clock: avg 1315.3 MHz sd 135.7 MHz min 1162 MHz max 1965 MHz
Power: avg 892.2 W min 255.023 W max 1024.35 W
Temp: avg 58.5 C min 45 C max 61 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.092     1965     255.0       45          none   |================================|
      51.800     1965     259.5       45          none   |================================|
     102.705     1965     259.5       45          none   |================================|
     153.560     1410     353.2       55          none   |=======================         |
     204.430     1410     353.2       55          none   |=======================         |
     255.236     1320     429.2       55    SwPowerCap   |=====================           |
     306.127     1320     429.2       55    SwPowerCap   |=====================           |
     356.952     1342     510.6       57    SwPowerCap   |======================          |
     407.932     1342     510.6       57    SwPowerCap   |======================          |
     459.018     1327     588.9       58    SwPowerCap   |======================          |
     509.982     1162     588.9       58    SwPowerCap   |===================             |
     560.867     1162     662.8       57    SwPowerCap   |===================             |
     611.790     1267     733.4       57    SwPowerCap   |=====================           |
     662.701     1267     733.4       57    SwPowerCap   |=====================           |
     713.596     1260     805.0       58    SwPowerCap   |=====================           |
     764.498     1260     805.0       58    SwPowerCap   |=====================           |
     815.325     1275     881.8       58    SwPowerCap   |=====================           |
     866.238     1275     881.8       58    SwPowerCap   |=====================           |
     917.096     1297     942.3       58    SwPowerCap   |=====================           |
     968.026     1297     942.3       58    SwPowerCap   |=====================           |
    1019.018     1320    1024.3       58    SwPowerCap   |=====================           |
    1069.985     1320    1024.3       58    SwPowerCap   |=====================           |
    1120.900     1282    1005.1       59    SwPowerCap   |=====================           |
    1171.772     1282    1005.1       59    SwPowerCap   |=====================           |
    1222.675     1267    1002.8       59    SwPowerCap   |=====================           |
    1273.447     1267    1002.8       59    SwPowerCap   |=====================           |
    1325.390     1290     997.7       59    SwPowerCap   |=====================           |
    1404.719     1290     997.7       59    SwPowerCap   |=====================           |
    1455.647     1282     991.1       59    SwPowerCap   |=====================           |
    1512.680     1327     985.3       59    SwPowerCap   |======================          |
    1563.625     1327     985.3       59    SwPowerCap   |======================          |
    1614.595     1267     990.3       59    SwPowerCap   |=====================           |
    1665.499     1267     990.3       59    SwPowerCap   |=====================           |
    1716.299     1282     990.2       59    SwPowerCap   |=====================           |
    1767.245     1282     990.2       59    SwPowerCap   |=====================           |
    1818.040     1357     990.4       60    SwPowerCap   |======================          |
    1868.932     1357     990.4       60    SwPowerCap   |======================          |
    1919.784     1267     990.1       60    SwPowerCap   |=====================           |
    1970.689     1267     990.1       60    SwPowerCap   |=====================           |
    2021.540     1342     990.3       59    SwPowerCap   |======================          |
    2072.482     1342     990.3       59    SwPowerCap   |======================          |
    2124.383     1305     990.5       60    SwPowerCap   |=====================           |
    2175.255     1305     990.5       60    SwPowerCap   |=====================           |
    2226.167     1282     991.3       60    SwPowerCap   |=====================           |
    2276.960     1282     991.3       60    SwPowerCap   |=====================           |
    2327.884     1282     989.2       60    SwPowerCap   |=====================           |
    2378.767     1282     989.2       60    SwPowerCap   |=====================           |
    2429.768     1327     994.0       60    SwPowerCap   |======================          |
    2480.798     1327     994.0       60    SwPowerCap   |======================          |
    2531.702     1290     996.0       60    SwPowerCap   |=====================           |
    2582.612     1290     996.0       60    SwPowerCap   |=====================           |
    2633.561     1230     993.6       59    SwPowerCap   |====================            |
    2684.426     1230     993.6       59    SwPowerCap   |====================            |
    2735.261     1282     992.9       60    SwPowerCap   |=====================           |
    2786.171     1282     992.9       60    SwPowerCap   |=====================           |
    2836.947     1267     992.9       60    SwPowerCap   |=====================           |
    2887.827     1267     992.9       60    SwPowerCap   |=====================           |
    2938.676     1297     990.3       60    SwPowerCap   |=====================           |
    2989.557     1297     990.3       60    SwPowerCap   |=====================           |
    3040.512     1305     994.7       60    SwPowerCap   |=====================           |
    3091.457     1305     994.7       60    SwPowerCap   |=====================           |
    3142.380     1267     995.4       60    SwPowerCap   |=====================           |
    3193.229     1267     995.4       60    SwPowerCap   |=====================           |
    3244.174     1267     994.6       60    SwPowerCap   |=====================           |
    3294.977     1267     994.6       60    SwPowerCap   |=====================           |
    3345.911     1252     994.5       60    SwPowerCap   |====================            |
    3396.740     1252     994.5       60    SwPowerCap   |====================            |
    3447.645     1252     992.1       60    SwPowerCap   |====================            |
    3498.547     1252     992.1       60    SwPowerCap   |====================            |
    3549.453     1290     990.9       60    SwPowerCap   |=====================           |
    3600.385     1290     990.9       60    SwPowerCap   |=====================           |
    3651.322     1305     991.3       60    SwPowerCap   |=====================           |
    3702.242     1305     991.3       60    SwPowerCap   |=====================           |
    3753.085     1282     993.8       60    SwPowerCap   |=====================           |
    3804.011     1282     993.8       60    SwPowerCap   |=====================           |
    3854.816     1267     993.6       60    SwPowerCap   |=====================           |
    3905.723     1267     993.6       60    SwPowerCap   |=====================           |
    3956.545     1320     995.4       61    SwPowerCap   |=====================           |
Average Runtime: 797.007 us
Average Throughput: 1379.55 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3970.286 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3948 J (avg 994.6 W over window)
SM Clock: avg 1275.0 MHz sd 144.6 MHz min 1132 MHz max 1965 MHz
Power: avg 890.6 W min 242.598 W max 1004.07 W
Temp: avg 47.1 C min 33 C max 49 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.168     1965     242.7       33          none   |================================|
      51.935     1965     242.6       33          none   |================================|
     102.661     1965     242.6       33          none   |================================|
     153.532     1387     330.3       42    SwPowerCap   |=======================         |
     204.309     1297     330.3       42    SwPowerCap   |=====================           |
     255.308     1297     406.2       43    SwPowerCap   |=====================           |
     306.078     1365     406.2       43    SwPowerCap   |======================          |
     357.051     1365     485.0       45    SwPowerCap   |======================          |
     407.807     1305     567.3       46    SwPowerCap   |=====================           |
     458.732     1305     567.3       46    SwPowerCap   |=====================           |
     509.507     1132     630.9       46    SwPowerCap   |==================              |
     560.464     1132     630.9       46    SwPowerCap   |==================              |
     611.322     1207     712.3       46    SwPowerCap   |====================            |
     662.334     1207     712.3       46    SwPowerCap   |====================            |
     713.114     1185     782.4       46    SwPowerCap   |===================             |
     764.040     1185     782.4       46    SwPowerCap   |===================             |
     814.873     1290     858.9       47    SwPowerCap   |=====================           |
     865.798     1290     858.9       47    SwPowerCap   |=====================           |
     916.688     1237     933.7       47    SwPowerCap   |====================            |
     967.613     1237     933.7       47    SwPowerCap   |====================            |
    1018.456     1275     995.3       47    SwPowerCap   |=====================           |
    1069.381     1275     995.3       47    SwPowerCap   |=====================           |
    1120.167     1237    1004.1       47    SwPowerCap   |====================            |
    1171.088     1237    1004.1       47    SwPowerCap   |====================            |
    1221.964     1290    1000.9       47    SwPowerCap   |=====================           |
    1272.877     1290    1000.9       47    SwPowerCap   |=====================           |
    1323.737     1222     996.2       48    SwPowerCap   |====================            |
    1374.560     1222     996.2       48    SwPowerCap   |====================            |
    1425.503     1267     989.0       48    SwPowerCap   |=====================           |
    1476.298     1267     989.0       48    SwPowerCap   |=====================           |
    1527.217     1237     989.3       48    SwPowerCap   |====================            |
    1578.071     1237     989.3       48    SwPowerCap   |====================            |
    1629.109     1237     994.6       48    SwPowerCap   |====================            |
    1679.980     1237     994.6       48    SwPowerCap   |====================            |
    1730.865     1230     996.3       48    SwPowerCap   |====================            |
    1781.773     1230     996.3       48    SwPowerCap   |====================            |
    1832.702     1275     997.1       48    SwPowerCap   |=====================           |
    1883.634     1275     997.1       48    SwPowerCap   |=====================           |
    1934.504     1222     997.2       48    SwPowerCap   |====================            |
    1985.450     1222     997.2       48    SwPowerCap   |====================            |
    2036.296     1267     996.4       48    SwPowerCap   |=====================           |
    2087.226     1267     996.4       48    SwPowerCap   |=====================           |
    2138.058     1237     994.9       48    SwPowerCap   |====================            |
    2188.960     1237     994.9       48    SwPowerCap   |====================            |
    2239.870     1252     996.8       48    SwPowerCap   |====================            |
    2290.760     1252     996.8       48    SwPowerCap   |====================            |
    2341.732     1237     996.9       48    SwPowerCap   |====================            |
    2392.622     1237     996.9       48    SwPowerCap   |====================            |
    2443.502     1185     997.6       48    SwPowerCap   |===================             |
    2494.291     1185     997.6       48    SwPowerCap   |===================             |
    2545.201     1267     996.5       48    SwPowerCap   |=====================           |
    2596.236     1267     996.5       48    SwPowerCap   |=====================           |
    2647.115     1222     997.9       49    SwPowerCap   |====================            |
    2698.013     1222     997.9       49    SwPowerCap   |====================            |
    2748.895     1252     996.8       49    SwPowerCap   |====================            |
    2799.870     1252     996.8       49    SwPowerCap   |====================            |
    2850.759     1237     997.9       49    SwPowerCap   |====================            |
    2901.628     1237     997.9       49    SwPowerCap   |====================            |
    2952.502     1222     996.6       49    SwPowerCap   |====================            |
    3003.423     1222     996.6       49    SwPowerCap   |====================            |
    3054.255     1267     996.9       49    SwPowerCap   |=====================           |
    3105.187     1267     996.9       49    SwPowerCap   |=====================           |
    3156.029     1207     997.2       49    SwPowerCap   |====================            |
    3206.933     1267     997.2       49    SwPowerCap   |=====================           |
    3257.773     1267     997.9       49    SwPowerCap   |=====================           |
    3308.690     1275     997.5       49    SwPowerCap   |=====================           |
    3359.618     1275     997.5       49    SwPowerCap   |=====================           |
    3410.490     1237     997.7       49    SwPowerCap   |====================            |
    3461.366     1237     997.7       49    SwPowerCap   |====================            |
    3512.165     1290     998.9       49    SwPowerCap   |=====================           |
    3563.108     1290     998.9       49    SwPowerCap   |=====================           |
    3614.112     1215     998.2       49    SwPowerCap   |====================            |
    3665.065     1215     998.2       49    SwPowerCap   |====================            |
    3715.968     1260     997.7       49    SwPowerCap   |=====================           |
    3766.883     1260     997.7       49    SwPowerCap   |=====================           |
    3817.775     1185     996.4       49    SwPowerCap   |===================             |
    3868.678     1185     996.4       49    SwPowerCap   |===================             |
    3919.596     1192     997.2       49    SwPowerCap   |===================             |
Average Runtime: 788.055 us
Average Throughput: 1395.22 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3961.618 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3952 J (avg 997.6 W over window)
SM Clock: avg 1320.6 MHz sd 137.8 MHz min 1207 MHz max 1965 MHz
Power: avg 892.1 W min 249.061 W max 1030.24 W
Temp: avg 54.2 C min 41 C max 56 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.103     1965     249.1       41          none   |================================|
      51.493     1965     250.1       41          none   |================================|
     102.301     1965     250.1       41          none   |================================|
     152.994     1567     351.7       48    SwPowerCap   |==========================      |
     203.802     1567     351.7       48    SwPowerCap   |==========================      |
     254.537     1237     425.4       51    SwPowerCap   |====================            |
     305.358     1237     425.4       51    SwPowerCap   |====================            |
     356.170     1327     506.1       51    SwPowerCap   |======================          |
     406.965     1312     506.1       51    SwPowerCap   |=====================           |
     457.768     1312     584.1       53    SwPowerCap   |=====================           |
     508.565     1207     584.1       53    SwPowerCap   |====================            |
     559.506     1207     652.7       53    SwPowerCap   |====================            |
     610.299     1252     719.3       53    SwPowerCap   |====================            |
     661.123     1252     719.3       53    SwPowerCap   |====================            |
     711.960     1297     803.6       53    SwPowerCap   |=====================           |
     762.781     1297     803.6       53    SwPowerCap   |=====================           |
     813.523     1305     865.8       54    SwPowerCap   |=====================           |
     864.304     1305     865.8       54    SwPowerCap   |=====================           |
     914.988     1305     953.4       54    SwPowerCap   |=====================           |
     965.792     1305     953.4       54    SwPowerCap   |=====================           |
    1016.563     1312    1030.2       54    SwPowerCap   |=====================           |
    1067.320     1312    1030.2       54    SwPowerCap   |=====================           |
    1118.082     1267    1001.9       55    SwPowerCap   |=====================           |
    1168.769     1267    1001.9       55    SwPowerCap   |=====================           |
    1219.574     1327     996.6       55    SwPowerCap   |======================          |
    1270.315     1327     996.6       55    SwPowerCap   |======================          |
    1321.123     1267     994.8       55    SwPowerCap   |=====================           |
    1371.965     1267     994.8       55    SwPowerCap   |=====================           |
    1422.778     1275     990.5       55    SwPowerCap   |=====================           |
    1473.565     1275     990.5       55    SwPowerCap   |=====================           |
    1524.395     1290     988.4       55    SwPowerCap   |=====================           |
    1575.338     1290     988.4       55    SwPowerCap   |=====================           |
    1626.167     1290     993.8       55    SwPowerCap   |=====================           |
    1676.982     1290     993.8       55    SwPowerCap   |=====================           |
    1727.816     1290     993.7       55    SwPowerCap   |=====================           |
    1778.628     1290     993.7       55    SwPowerCap   |=====================           |
    1829.374     1282     993.4       55    SwPowerCap   |=====================           |
    1880.195     1282     993.4       55    SwPowerCap   |=====================           |
    1930.821     1290     992.7       55    SwPowerCap   |=====================           |
    1981.619     1290     992.7       55    SwPowerCap   |=====================           |
    2032.348     1290     990.1       55    SwPowerCap   |=====================           |
    2083.092     1290     990.1       55    SwPowerCap   |=====================           |
    2133.873     1290     990.7       55    SwPowerCap   |=====================           |
    2184.536     1290     990.7       55    SwPowerCap   |=====================           |
    2235.382     1290     992.8       55    SwPowerCap   |=====================           |
    2286.098     1290     992.8       55    SwPowerCap   |=====================           |
    2336.876     1290     992.7       55    SwPowerCap   |=====================           |
    2387.654     1290     992.7       55    SwPowerCap   |=====================           |
    2438.451     1290     993.3       55    SwPowerCap   |=====================           |
    2489.234     1290     993.3       55    SwPowerCap   |=====================           |
    2540.213     1305     992.3       55    SwPowerCap   |=====================           |
    2591.020     1305     992.3       55    SwPowerCap   |=====================           |
    2641.810     1290     993.9       56    SwPowerCap   |=====================           |
    2692.631     1290     993.9       56    SwPowerCap   |=====================           |
    2743.436     1275     994.2       56    SwPowerCap   |=====================           |
    2794.223     1275     994.2       56    SwPowerCap   |=====================           |
    2844.959     1297     994.6       56    SwPowerCap   |=====================           |
    2895.773     1297     994.6       56    SwPowerCap   |=====================           |
    2946.434     1297     995.4       56    SwPowerCap   |=====================           |
    2997.303     1297     995.4       56    SwPowerCap   |=====================           |
    3047.915     1282     996.1       56    SwPowerCap   |=====================           |
    3098.773     1282     996.1       56    SwPowerCap   |=====================           |
    3149.415     1290     997.0       56    SwPowerCap   |=====================           |
    3200.177     1290     997.0       56    SwPowerCap   |=====================           |
    3250.908     1282     997.6       56    SwPowerCap   |=====================           |
    3301.707     1282     997.6       56    SwPowerCap   |=====================           |
    3352.474     1282     997.8       56    SwPowerCap   |=====================           |
    3403.303     1282     997.8       56    SwPowerCap   |=====================           |
    3454.078     1312     997.7       56    SwPowerCap   |=====================           |
    3504.855     1312     997.7       56    SwPowerCap   |=====================           |
    3555.768     1297     998.1       56    SwPowerCap   |=====================           |
    3606.606     1297     998.1       56    SwPowerCap   |=====================           |
    3657.313     1290     997.6       56    SwPowerCap   |=====================           |
    3708.122     1290     997.6       56    SwPowerCap   |=====================           |
    3758.902     1290     997.1       56    SwPowerCap   |=====================           |
    3809.636     1290     997.1       56    SwPowerCap   |=====================           |
    3860.421     1290     996.4       56    SwPowerCap   |=====================           |
    3911.100     1275     996.4       56    SwPowerCap   |=====================           |
Average Runtime: 785.507 us
Average Throughput: 1399.75 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 3966.282 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3935 J (avg 992.2 W over window)
SM Clock: avg 1262.6 MHz sd 150.3 MHz min 1147 MHz max 1965 MHz
Power: avg 882.4 W min 207.981 W max 1009.26 W
Temp: avg 48.4 C min 33 C max 51 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.225     1965     208.0       33          none   |================================|
      51.934     1965     222.3       33          none   |================================|
     102.963     1965     222.3       33          none   |================================|
     153.647     1417     319.6       44    SwPowerCap   |=======================         |
     204.651     1417     319.6       44    SwPowerCap   |=======================         |
     255.353     1237     402.4       44    SwPowerCap   |====================            |
     306.411     1237     402.4       44    SwPowerCap   |====================            |
     357.106     1305     485.1       46    SwPowerCap   |=====================           |
     408.061     1305     485.1       46    SwPowerCap   |=====================           |
     458.775     1342     572.6       47    SwPowerCap   |======================          |
     509.779     1342     572.6       47    SwPowerCap   |======================          |
     560.464     1147     652.1       46    SwPowerCap   |===================             |
     611.460     1147     652.1       46    SwPowerCap   |===================             |
     662.149     1222     731.7       47    SwPowerCap   |====================            |
     712.988     1222     731.7       47    SwPowerCap   |====================            |
     763.670     1170     799.7       47    SwPowerCap   |===================             |
     814.393     1170     799.7       47    SwPowerCap   |===================             |
     865.085     1282     875.6       48    SwPowerCap   |=====================           |
     915.872     1282     875.6       48    SwPowerCap   |=====================           |
     966.593     1222     949.4       48    SwPowerCap   |====================            |
    1017.417     1222     949.4       48    SwPowerCap   |====================            |
    1068.179     1245    1009.3       48    SwPowerCap   |====================            |
    1119.008     1230    1009.3       48    SwPowerCap   |====================            |
    1169.839     1230    1003.4       48    SwPowerCap   |====================            |
    1220.640     1192    1003.4       48    SwPowerCap   |===================             |
    1271.457     1192     996.5       48    SwPowerCap   |===================             |
    1323.459     1267     995.2       48    SwPowerCap   |=====================           |
    1374.328     1267     995.2       48    SwPowerCap   |=====================           |
    1425.211     1267     990.2       49    SwPowerCap   |=====================           |
    1476.084     1267     990.2       49    SwPowerCap   |=====================           |
    1526.956     1312     989.8       49    SwPowerCap   |=====================           |
    1577.840     1312     989.8       49    SwPowerCap   |=====================           |
    1628.695     1170     990.9       49    SwPowerCap   |===================             |
    1679.590     1170     990.9       49    SwPowerCap   |===================             |
    1730.393     1170     996.4       49    SwPowerCap   |===================             |
    1781.196     1170     996.4       49    SwPowerCap   |===================             |
    1831.958     1267     994.0       50    SwPowerCap   |=====================           |
    1882.723     1267     994.0       50    SwPowerCap   |=====================           |
    1933.585     1267     995.7       50    SwPowerCap   |=====================           |
    1984.382     1267     995.7       50    SwPowerCap   |=====================           |
    2035.263     1185     996.8       50    SwPowerCap   |===================             |
    2086.169     1185     996.8       50    SwPowerCap   |===================             |
    2137.031     1245     994.8       50    SwPowerCap   |====================            |
    2187.889     1245     994.8       50    SwPowerCap   |====================            |
    2238.767     1170     994.1       49    SwPowerCap   |===================             |
    2289.639     1170     994.1       49    SwPowerCap   |===================             |
    2340.660     1275     991.8       50    SwPowerCap   |=====================           |
    2391.571     1275     991.8       50    SwPowerCap   |=====================           |
    2442.433     1237     990.8       50    SwPowerCap   |====================            |
    2493.319     1237     990.8       50    SwPowerCap   |====================            |
    2544.210     1170     991.2       50    SwPowerCap   |===================             |
    2595.094     1170     991.2       50    SwPowerCap   |===================             |
    2645.945     1192     989.7       50    SwPowerCap   |===================             |
    2696.852     1192     989.7       50    SwPowerCap   |===================             |
    2747.654     1275     990.0       50    SwPowerCap   |=====================           |
    2798.453     1275     990.0       50    SwPowerCap   |=====================           |
    2849.206     1170     990.1       50    SwPowerCap   |===================             |
    2899.969     1170     990.1       50    SwPowerCap   |===================             |
    2950.774     1275     990.1       50    SwPowerCap   |=====================           |
    3001.617     1275     990.1       50    SwPowerCap   |=====================           |
    3052.456     1237     987.4       50    SwPowerCap   |====================            |
    3103.431     1237     987.4       50    SwPowerCap   |====================            |
    3154.377     1207     989.1       50    SwPowerCap   |====================            |
    3205.319     1207     989.1       50    SwPowerCap   |====================            |
    3256.232     1237     989.8       51    SwPowerCap   |====================            |
    3306.285     1237     989.8       51    SwPowerCap   |====================            |
    3357.130     1222     992.6       51    SwPowerCap   |====================            |
    3407.990     1222     992.6       51    SwPowerCap   |====================            |
    3458.829     1230     989.6       51    SwPowerCap   |====================            |
    3509.669     1230     989.6       51    SwPowerCap   |====================            |
    3560.522     1230     990.6       51    SwPowerCap   |====================            |
    3611.402     1230     990.6       51    SwPowerCap   |====================            |
    3662.250     1215     991.3       51    SwPowerCap   |====================            |
    3713.086     1215     991.3       51    SwPowerCap   |====================            |
    3763.686     1177     992.0       51    SwPowerCap   |===================             |
    3814.236     1177     992.0       51    SwPowerCap   |===================             |
    3864.863     1237     993.3       51    SwPowerCap   |====================            |
    3915.598     1237     993.3       51    SwPowerCap   |====================            |
Average Runtime: 788.099 us
Average Throughput: 1395.14 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
Window: 3961.356 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3929 J (avg 992.0 W over window)
SM Clock: avg 1327.0 MHz sd 151.0 MHz min 1185 MHz max 1965 MHz
Power: avg 889.6 W min 266.321 W max 1014.94 W
Temp: avg 61.8 C min 49 C max 64 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.091     1965     266.3       49          none   |================================|
      50.962     1965     266.3       49          none   |================================|
     101.563     1965     310.4       49          none   |================================|
     152.386     1965     310.4       49          none   |================================|
     203.021     1320     395.8       58    SwPowerCap   |=====================           |
     253.829     1320     395.8       58    SwPowerCap   |=====================           |
     304.547     1350     468.0       59    SwPowerCap   |======================          |
     354.679     1350     468.0       59    SwPowerCap   |======================          |
     405.516     1350     536.7       61    SwPowerCap   |======================          |
     456.448     1350     536.7       61    SwPowerCap   |======================          |
     507.151     1267     622.0       61    SwPowerCap   |=====================           |
     558.142     1185     622.0       61    SwPowerCap   |===================             |
     608.846     1185     689.7       61    SwPowerCap   |===================             |
     658.898     1312     689.7       61    SwPowerCap   |=====================           |
     709.676     1312     762.5       61    SwPowerCap   |=====================           |
     760.682     1245     820.8       61    SwPowerCap   |====================            |
     811.427     1245     820.8       62    SwPowerCap   |====================            |
     862.489     1305     908.9       62    SwPowerCap   |=====================           |
     913.236     1305     908.9       62    SwPowerCap   |=====================           |
     964.295     1267     978.6       62    SwPowerCap   |=====================           |
    1015.094     1267     978.6       62    SwPowerCap   |=====================           |
    1066.084     1297    1014.9       62    SwPowerCap   |=====================           |
    1116.878     1297    1014.9       62    SwPowerCap   |=====================           |
    1167.826     1297    1000.3       62    SwPowerCap   |=====================           |
    1218.557     1297    1000.3       62    SwPowerCap   |=====================           |
    1269.518     1312     999.9       63    SwPowerCap   |=====================           |
    1320.305     1312     999.9       63    SwPowerCap   |=====================           |
    1371.364     1305     991.5       63    SwPowerCap   |=====================           |
    1422.173     1305     991.5       63    SwPowerCap   |=====================           |
    1472.261     1275     988.4       63    SwPowerCap   |=====================           |
    1523.102     1275     988.4       63    SwPowerCap   |=====================           |
    1573.221     1245     992.1       63    SwPowerCap   |====================            |
    1624.388     1245     992.1       63    SwPowerCap   |====================            |
    1674.692     1297     992.2       63    SwPowerCap   |=====================           |
    1725.788     1297     992.2       63    SwPowerCap   |=====================           |
    1776.112     1282     991.3       63    SwPowerCap   |=====================           |
    1827.112     1282     991.3       63    SwPowerCap   |=====================           |
    1878.257     1297     989.8       63    SwPowerCap   |=====================           |
    1929.237     1297     989.8       63    SwPowerCap   |=====================           |
    1979.468     1312     990.1       63    SwPowerCap   |=====================           |
    2030.393     1312     990.1       63    SwPowerCap   |=====================           |
    2080.613     1312     996.8       63    SwPowerCap   |=====================           |
    2131.543     1312     996.8       63    SwPowerCap   |=====================           |
    2181.706     1297     998.3       63    SwPowerCap   |=====================           |
    2232.588     1297     998.3       63    SwPowerCap   |=====================           |
    2282.775     1297     996.0       63    SwPowerCap   |=====================           |
    2333.713     1297     996.0       63    SwPowerCap   |=====================           |
    2383.895     1245     993.1       63    SwPowerCap   |====================            |
    2434.798     1245     993.1       63    SwPowerCap   |====================            |
    2484.980     1297     991.4       63    SwPowerCap   |=====================           |
    2535.978     1297     991.4       63    SwPowerCap   |=====================           |
    2586.706     1297     993.3       63    SwPowerCap   |=====================           |
    2637.838     1297     993.3       63    SwPowerCap   |=====================           |
    2687.992     1305     996.7       63    SwPowerCap   |=====================           |
    2738.851     1305     996.7       63    SwPowerCap   |=====================           |
    2789.810     1297     997.1       63    SwPowerCap   |=====================           |
    2840.818     1297     997.1       63    SwPowerCap   |=====================           |
    2892.018     1312     996.1       63    SwPowerCap   |=====================           |
    2943.035     1312     996.1       63    SwPowerCap   |=====================           |
    2994.161     1297     995.2       63    SwPowerCap   |=====================           |
    3045.190     1297     995.2       63    SwPowerCap   |=====================           |
    3096.412     1297     991.1       63    SwPowerCap   |=====================           |
    3147.457     1297     991.1       63    SwPowerCap   |=====================           |
    3197.946     1267     989.1       63    SwPowerCap   |=====================           |
    3248.898     1267     989.1       63    SwPowerCap   |=====================           |
    3299.224     1297     988.0       63    SwPowerCap   |=====================           |
    3350.014     1297     988.0       63    SwPowerCap   |=====================           |
    3401.169     1297     990.9       63    SwPowerCap   |=====================           |
    3452.174     1297     990.9       63    SwPowerCap   |=====================           |
    3503.318     1297     991.2       64    SwPowerCap   |=====================           |
    3554.174     1297     991.2       64    SwPowerCap   |=====================           |
    3605.353     1282     989.3       64    SwPowerCap   |=====================           |
    3656.103     1282     989.3       64    SwPowerCap   |=====================           |
    3707.327     1297     988.3       64    SwPowerCap   |=====================           |
    3758.179     1297     988.3       64    SwPowerCap   |=====================           |
    3809.314     1297     989.0       63    SwPowerCap   |=====================           |
    3859.993     1297     989.0       63    SwPowerCap   |=====================           |
    3910.850     1297     989.9       64    SwPowerCap   |=====================           |
Average Runtime: 788.837 us
Average Throughput: 1393.84 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 4020.975 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4013 J (avg 998.2 W over window)
SM Clock: avg 1275.0 MHz sd 143.8 MHz min 1170 MHz max 1965 MHz
Power: avg 888.3 W min 266.226 W max 1020.18 W
Temp: avg 64.7 C min 51 C max 66 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.098     1965     266.2       52          none   |================================|
      51.707     1965     279.8       51          none   |================================|
     102.651     1965     279.8       51          none   |================================|
     153.539     1312     371.2       61          none   |=====================           |
     204.460     1312     371.2       61          none   |=====================           |
     255.372     1320     430.5       62    SwPowerCap   |=====================           |
     306.258     1320     430.5       62    SwPowerCap   |=====================           |
     357.188     1320     528.9       63    SwPowerCap   |=====================           |
     408.103     1320     528.9       63    SwPowerCap   |=====================           |
     459.047     1297     606.1       64    SwPowerCap   |=====================           |
     509.917     1297     606.1       64    SwPowerCap   |=====================           |
     560.820     1305     665.7       64    SwPowerCap   |=====================           |
     611.788     1305     665.7       64    SwPowerCap   |=====================           |
     662.693     1207     747.2       64    SwPowerCap   |====================            |
     713.447     1207     747.2       64    SwPowerCap   |====================            |
     764.389     1290     805.3       64    SwPowerCap   |=====================           |
     815.242     1290     805.3       64    SwPowerCap   |=====================           |
     866.120     1290     890.2       65    SwPowerCap   |=====================           |
     917.017     1290     890.2       65    SwPowerCap   |=====================           |
     967.887     1215     947.1       65    SwPowerCap   |====================            |
    1018.775     1215     947.1       65    SwPowerCap   |====================            |
    1069.625     1305    1020.2       65    SwPowerCap   |=====================           |
    1120.541     1305    1020.2       65    SwPowerCap   |=====================           |
    1171.387     1275    1005.5       65    SwPowerCap   |=====================           |
    1222.316     1275    1005.5       65    SwPowerCap   |=====================           |
    1273.251     1282    1005.1       65    SwPowerCap   |=====================           |
    1324.144     1282    1005.1       65    SwPowerCap   |=====================           |
    1375.044     1200     994.7       65    SwPowerCap   |====================            |
    1425.988     1200     994.7       65    SwPowerCap   |====================            |
    1476.891     1252     989.5       65    SwPowerCap   |====================            |
    1527.835     1290     989.5       65    SwPowerCap   |=====================           |
    1578.801     1290     981.6       65    SwPowerCap   |=====================           |
    1629.797     1192     981.6       65    SwPowerCap   |===================             |
    1680.741     1192     984.0       65    SwPowerCap   |===================             |
    1731.567     1252     988.4       66    SwPowerCap   |====================            |
    1782.493     1252     988.4       66    SwPowerCap   |====================            |
    1833.322     1275     988.4       66    SwPowerCap   |=====================           |
    1884.285     1275     988.4       66    SwPowerCap   |=====================           |
    1935.172     1237     989.5       66    SwPowerCap   |====================            |
    1986.023     1237     989.5       66    SwPowerCap   |====================            |
    2036.978     1312     990.5       66    SwPowerCap   |=====================           |
    2087.787     1312     990.5       66    SwPowerCap   |=====================           |
    2138.689     1237     986.6       66    SwPowerCap   |====================            |
    2189.578     1237     986.6       66    SwPowerCap   |====================            |
    2240.479     1207     985.1       66    SwPowerCap   |====================            |
    2291.288     1207     985.1       66    SwPowerCap   |====================            |
    2342.182     1215     985.7       66    SwPowerCap   |====================            |
    2392.919     1215     985.7       66    SwPowerCap   |====================            |
    2443.925     1185     986.7       66    SwPowerCap   |===================             |
    2494.677     1185     986.7       66    SwPowerCap   |===================             |
    2545.725     1222     988.6       66    SwPowerCap   |====================            |
    2596.500     1222     988.6       66    SwPowerCap   |====================            |
    2647.435     1267     986.2       66    SwPowerCap   |=====================           |
    2698.188     1267     986.2       66    SwPowerCap   |=====================           |
    2749.116     1170     987.0       66    SwPowerCap   |===================             |
    2799.922     1170     987.0       66    SwPowerCap   |===================             |
    2850.922     1200     985.6       66    SwPowerCap   |====================            |
    2901.698     1200     985.6       66    SwPowerCap   |====================            |
    2952.740     1237     983.7       66    SwPowerCap   |====================            |
    3003.497     1237     983.7       66    SwPowerCap   |====================            |
    3054.365     1260     985.0       66    SwPowerCap   |=====================           |
    3105.111     1260     985.0       66    SwPowerCap   |=====================           |
    3156.132     1237     986.0       66    SwPowerCap   |====================            |
    3206.893     1237     986.0       66    SwPowerCap   |====================            |
    3257.921     1185     984.7       66    SwPowerCap   |===================             |
    3308.675     1185     984.7       66    SwPowerCap   |===================             |
    3359.729     1192     984.9       66    SwPowerCap   |===================             |
    3410.491     1192     984.9       66    SwPowerCap   |===================             |
    3461.547     1170     985.2       66    SwPowerCap   |===================             |
    3512.292     1170     985.2       66    SwPowerCap   |===================             |
    3563.324     1260     986.0       66    SwPowerCap   |=====================           |
    3614.202     1260     986.0       66    SwPowerCap   |=====================           |
    3665.176     1275     985.7       66    SwPowerCap   |=====================           |
    3715.924     1275     985.7       66    SwPowerCap   |=====================           |
    3766.851     1237     986.0       66    SwPowerCap   |====================            |
    3817.607     1237     986.0       66    SwPowerCap   |====================            |
    3868.583     1237     985.3       66    SwPowerCap   |====================            |
    3919.344     1237     985.3       66    SwPowerCap   |====================            |
    3970.264     1237     986.1       66    SwPowerCap   |====================            |
Average Runtime: 807.735 us
Average Throughput: 1361.23 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
Window: 4065.196 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4022 J (avg 989.6 W over window)
SM Clock: avg 1268.0 MHz sd 129.7 MHz min 1087 MHz max 1965 MHz
Power: avg 883.0 W min 246.502 W max 1001.31 W
Temp: avg 47.4 C min 34 C max 50 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.094     1965     246.5       34          none   |================================|
      51.036     1965     246.5       34          none   |================================|
     102.071     1440     304.9       42          none   |=======================         |
     152.823     1440     304.9       42          none   |=======================         |
     202.869     1267     384.0       44    SwPowerCap   |=====================           |
     253.642     1267     384.0       44    SwPowerCap   |=====================           |
     304.706     1312     463.5       45    SwPowerCap   |=====================           |
     355.467     1312     463.5       45    SwPowerCap   |=====================           |
     406.538     1290     539.3       46    SwPowerCap   |=====================           |
     457.480     1290     539.3       46    SwPowerCap   |=====================           |
     507.542     1087     605.9       45    SwPowerCap   |==================              |
     558.311     1087     605.9       45    SwPowerCap   |==================              |
     609.365     1312     679.0       45    SwPowerCap   |=====================           |
     660.152     1312     679.0       45    SwPowerCap   |=====================           |
     711.204     1320     756.9       47    SwPowerCap   |=====================           |
     761.972     1320     756.9       47    SwPowerCap   |=====================           |
     812.863     1252     818.6       47    SwPowerCap   |====================            |
     863.585     1252     818.6       47    SwPowerCap   |====================            |
     914.391     1267     892.1       47    SwPowerCap   |=====================           |
     965.154     1267     892.1       47    SwPowerCap   |=====================           |
    1016.029     1290     978.7       48    SwPowerCap   |=====================           |
    1066.805     1290     978.7       48    SwPowerCap   |=====================           |
    1117.864     1155    1001.3       47    SwPowerCap   |===================             |
    1168.645     1155    1001.3       47    SwPowerCap   |===================             |
    1218.674     1260     993.8       48    SwPowerCap   |=====================           |
    1269.447     1260     993.8       48    SwPowerCap   |=====================           |
    1319.474     1260     990.8       48    SwPowerCap   |=====================           |
    1370.232     1260     990.8       48    SwPowerCap   |=====================           |
    1420.320     1312     984.8       48    SwPowerCap   |=====================           |
    1471.097     1312     984.8       48    SwPowerCap   |=====================           |
    1523.169     1192     982.8       48    SwPowerCap   |===================             |
    1573.905     1305     982.8       48    SwPowerCap   |=====================           |
    1624.982     1305     991.0       48    SwPowerCap   |=====================           |
    1675.761     1192     991.3       48    SwPowerCap   |===================             |
    1726.779     1192     991.3       48    SwPowerCap   |===================             |
    1777.520     1155     987.7       48    SwPowerCap   |===================             |
    1828.460     1155     987.7       48    SwPowerCap   |===================             |
    1879.233     1290     985.8       48    SwPowerCap   |=====================           |
    1930.077     1290     985.8       48    SwPowerCap   |=====================           |
    1980.852     1252     985.9       48    SwPowerCap   |====================            |
    2031.812     1252     985.9       48    SwPowerCap   |====================            |
    2082.599     1267     984.5       48    SwPowerCap   |=====================           |
    2133.667     1267     984.5       48    SwPowerCap   |=====================           |
    2184.447     1192     987.0       48    SwPowerCap   |===================             |
    2235.531     1192     987.0       48    SwPowerCap   |===================             |
    2286.301     1192     985.2       48    SwPowerCap   |===================             |
    2337.329     1192     985.2       48    SwPowerCap   |===================             |
    2388.106     1297     984.4       48    SwPowerCap   |=====================           |
    2438.311     1297     984.4       48    SwPowerCap   |=====================           |
    2489.080     1357     984.1       50    SwPowerCap   |======================          |
    2540.203     1357     984.1       50    SwPowerCap   |======================          |
    2590.984     1125     986.5       48    SwPowerCap   |==================              |
    2642.042     1125     986.5       48    SwPowerCap   |==================              |
    2692.769     1222     985.1       49    SwPowerCap   |====================            |
    2743.834     1222     985.1       49    SwPowerCap   |====================            |
    2794.600     1267     984.2       49    SwPowerCap   |=====================           |
    2845.514     1267     984.2       49    SwPowerCap   |=====================           |
    2896.284     1177     987.1       49    SwPowerCap   |===================             |
    2947.057     1177     987.1       49    SwPowerCap   |===================             |
    2997.815     1155     987.6       49    SwPowerCap   |===================             |
    3048.741     1155     987.6       49    SwPowerCap   |===================             |
    3099.513     1260     987.4       49    SwPowerCap   |=====================           |
    3150.594     1260     987.4       49    SwPowerCap   |=====================           |
    3201.361     1192     987.5       49    SwPowerCap   |===================             |
    3252.444     1192     987.5       49    SwPowerCap   |===================             |
    3303.207     1290     987.1       49    SwPowerCap   |=====================           |
    3354.268     1290     987.1       49    SwPowerCap   |=====================           |
    3405.031     1260     990.0       49    SwPowerCap   |=====================           |
    3455.189     1260     990.0       49    SwPowerCap   |=====================           |
    3505.973     1290     990.8       49    SwPowerCap   |=====================           |
    3557.026     1290     990.8       49    SwPowerCap   |=====================           |
    3607.760     1252     988.1       49    SwPowerCap   |====================            |
    3658.764     1252     988.1       49    SwPowerCap   |====================            |
    3709.523     1192     989.8       49    SwPowerCap   |===================             |
    3760.451     1192     989.8       49    SwPowerCap   |===================             |
    3811.251     1245     989.6       49    SwPowerCap   |====================            |
    3862.117     1245     989.6       49    SwPowerCap   |====================            |
    3912.911     1290     988.2       49    SwPowerCap   |=====================           |
    3963.675     1290     988.2       49    SwPowerCap   |=====================           |
    4014.538     1237     990.0       49    SwPowerCap   |====================            |
Average Runtime: 807.691 us
Average Throughput: 1361.3 TFLOP/s
```

</details>

### 16384x4096x16384

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 4096 * 16384
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3994.320 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3912 J (avg 979.6 W over window)
SM Clock: avg 1281.1 MHz sd 143.1 MHz min 1170 MHz max 1965 MHz
Power: avg 891.7 W min 253.217 W max 1003.34 W
Temp: avg 59.3 C min 46 C max 61 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.105     1965     253.2       46          none   |================================|
      51.940     1965     293.8       46          none   |================================|
     102.834     1965     293.8       46          none   |================================|
     153.720     1237     373.7       54    SwPowerCap   |====================            |
     204.745     1237     373.7       54    SwPowerCap   |====================            |
     255.525     1335     451.3       56    SwPowerCap   |======================          |
     306.385     1335     451.3       56    SwPowerCap   |======================          |
     357.171     1305     530.5       57    SwPowerCap   |=====================           |
     407.993     1305     530.5       57    SwPowerCap   |=====================           |
     458.771     1305     605.3       58    SwPowerCap   |=====================           |
     509.585     1305     605.3       58    SwPowerCap   |=====================           |
     560.504     1305     669.7       59    SwPowerCap   |=====================           |
     611.374     1305     669.7       59    SwPowerCap   |=====================           |
     662.325     1222     750.0       58    SwPowerCap   |====================            |
     713.287     1222     750.0       58    SwPowerCap   |====================            |
     764.169     1230     823.4       59    SwPowerCap   |====================            |
     815.044     1230     823.4       59    SwPowerCap   |====================            |
     866.022     1215     894.6       59    SwPowerCap   |====================            |
     916.900     1215     894.6       59    SwPowerCap   |====================            |
     967.777     1237     969.2       59    SwPowerCap   |====================            |
    1018.736     1237     969.2       59    SwPowerCap   |====================            |
    1069.661     1275    1003.3       60    SwPowerCap   |=====================           |
    1120.593     1275    1003.3       60    SwPowerCap   |=====================           |
    1171.529     1237     997.7       60    SwPowerCap   |====================            |
    1222.526     1237     997.7       60    SwPowerCap   |====================            |
    1273.378     1252     994.7       60    SwPowerCap   |====================            |
    1324.346     1252     994.7       60    SwPowerCap   |====================            |
    1375.117     1305     991.5       60    SwPowerCap   |=====================           |
    1425.964     1305     991.5       60    SwPowerCap   |=====================           |
    1476.777     1192     988.7       60    SwPowerCap   |===================             |
    1527.582     1192     988.7       60    SwPowerCap   |===================             |
    1578.450     1297     985.1       60    SwPowerCap   |=====================           |
    1629.296     1297     985.1       60    SwPowerCap   |=====================           |
    1680.191     1170     991.6       61    SwPowerCap   |===================             |
    1731.088     1170     991.6       61    SwPowerCap   |===================             |
    1782.031     1177     993.0       60    SwPowerCap   |===================             |
    1832.956     1177     993.0       60    SwPowerCap   |===================             |
    1883.910     1222     994.4       60    SwPowerCap   |====================            |
    1934.786     1222     994.4       60    SwPowerCap   |====================            |
    1985.720     1275     992.4       60    SwPowerCap   |=====================           |
    2036.682     1275     992.4       60    SwPowerCap   |=====================           |
    2087.601     1237     992.5       60    SwPowerCap   |====================            |
    2138.527     1237     992.5       60    SwPowerCap   |====================            |
    2188.594     1305     992.9       60    SwPowerCap   |=====================           |
    2239.500     1305     992.9       60    SwPowerCap   |=====================           |
    2290.354     1267     992.5       61    SwPowerCap   |=====================           |
    2341.330     1267     992.5       61    SwPowerCap   |=====================           |
    2392.160     1290     992.9       60    SwPowerCap   |=====================           |
    2443.048     1290     992.9       60    SwPowerCap   |=====================           |
    2493.915     1230     994.1       61    SwPowerCap   |====================            |
    2544.675     1230     994.1       61    SwPowerCap   |====================            |
    2595.590     1230     992.2       61    SwPowerCap   |====================            |
    2646.437     1230     992.2       61    SwPowerCap   |====================            |
    2697.328     1275     989.2       61    SwPowerCap   |=====================           |
    2748.239     1230     989.2       61    SwPowerCap   |====================            |
    2799.150     1230     990.3       61    SwPowerCap   |====================            |
    2849.981     1312     990.3       61    SwPowerCap   |=====================           |
    2900.920     1312     992.0       61    SwPowerCap   |=====================           |
    2951.656     1275     992.5       61    SwPowerCap   |=====================           |
    3002.674     1275     992.5       61    SwPowerCap   |=====================           |
    3053.491     1312     992.0       61    SwPowerCap   |=====================           |
    3104.533     1312     992.0       61    SwPowerCap   |=====================           |
    3155.295     1245     992.9       61    SwPowerCap   |====================            |
    3205.651     1245     992.9       61    SwPowerCap   |====================            |
    3282.849     1237     992.5       61    SwPowerCap   |====================            |
    3333.590     1237     992.5       61    SwPowerCap   |====================            |
    3384.302     1290     991.5       61    SwPowerCap   |=====================           |
    3435.064     1290     991.5       61    SwPowerCap   |=====================           |
    3485.845     1192     990.8       61    SwPowerCap   |===================             |
    3536.647     1192     990.8       61    SwPowerCap   |===================             |
    3587.470     1200     993.3       61    SwPowerCap   |====================            |
    3638.317     1200     993.3       61    SwPowerCap   |====================            |
    3689.185     1207     993.8       61    SwPowerCap   |====================            |
    3740.088     1207     993.8       61    SwPowerCap   |====================            |
    3790.927     1305     990.5       61    SwPowerCap   |=====================           |
    3841.797     1305     990.5       61    SwPowerCap   |=====================           |
    3892.670     1222     991.9       61    SwPowerCap   |====================            |
    3943.534     1222     991.9       61    SwPowerCap   |====================            |
Average Runtime: 1595.84 us
Average Throughput: 1377.97 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 4020.189 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4034 J (avg 1003.5 W over window)
SM Clock: avg 1189.8 MHz sd 158.2 MHz min 1110 MHz max 1965 MHz
Power: avg 894.3 W min 259.328 W max 1018.96 W
Temp: avg 52.9 C min 39 C max 55 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.227     1965     259.3       40          none   |================================|
Stopping app - local entrypoint completed.
      51.379     1965     262.2       39          none   |================================|
     102.301     1965     262.2       39          none   |================================|
     153.264     1237     351.6       45          none   |====================            |
     204.148     1237     351.6       45          none   |====================            |
     255.125     1237     428.0       49    SwPowerCap   |====================            |
     306.020     1237     428.0       49    SwPowerCap   |====================            |
     356.899     1237     505.0       50    SwPowerCap   |====================            |
     407.832     1237     505.0       50    SwPowerCap   |====================            |
     458.773     1237     582.8       51    SwPowerCap   |====================            |
     509.684     1125     582.8       51    SwPowerCap   |==================              |
     560.599     1125     652.8       52    SwPowerCap   |==================              |
     611.531     1110     726.9       52    SwPowerCap   |==================              |
     662.360     1110     726.9       52    SwPowerCap   |==================              |
     713.264     1147     788.0       52    SwPowerCap   |===================             |
     764.106     1147     788.0       52    SwPowerCap   |===================             |
     814.952     1192     871.5       53    SwPowerCap   |===================             |
     865.766     1192     871.5       53    SwPowerCap   |===================             |
     916.628     1117     947.2       53    SwPowerCap   |==================              |
     967.540     1117     947.2       53    SwPowerCap   |==================              |
    1018.404     1170    1019.0       53    SwPowerCap   |===================             |
    1069.330     1170    1019.0       53    SwPowerCap   |===================             |
    1120.144     1132    1004.3       53    SwPowerCap   |==================              |
    1171.096     1132    1004.3       53    SwPowerCap   |==================              |
    1222.900     1200    1000.0       53    SwPowerCap   |====================            |
    1273.999     1200    1000.0       53    SwPowerCap   |====================            |
    1324.771     1132     997.4       54    SwPowerCap   |==================              |
    1374.966     1132     997.4       54    SwPowerCap   |==================              |
    1425.719     1132     994.5       54    SwPowerCap   |==================              |
    1476.768     1132     994.5       54    SwPowerCap   |==================              |
    1527.543     1125     995.1       54    SwPowerCap   |==================              |
    1578.581     1125     995.1       54    SwPowerCap   |==================              |
    1629.340     1132     994.4       54    SwPowerCap   |==================              |
    1680.366     1132     994.4       54    SwPowerCap   |==================              |
    1731.157     1177     997.0       54    SwPowerCap   |===================             |
    1781.961     1177     997.0       54    SwPowerCap   |===================             |
    1832.732     1147     998.2       54    SwPowerCap   |===================             |
    1883.571     1147     998.2       54    SwPowerCap   |===================             |
    1934.557     1140     994.6       54    SwPowerCap   |===================             |
    1985.552     1140     994.6       54    SwPowerCap   |===================             |
    2036.297     1110     995.9       54    SwPowerCap   |==================              |
    2086.335     1110     995.9       54    SwPowerCap   |==================              |
    2137.104     1155     994.7       54    SwPowerCap   |===================             |
    2188.154     1155     994.7       54    SwPowerCap   |===================             |
    2238.897     1192     995.5       54    SwPowerCap   |===================             |
    2289.976     1192     995.5       54    SwPowerCap   |===================             |
    2340.759     1132     995.7       55    SwPowerCap   |==================              |
    2390.964     1132     995.7       55    SwPowerCap   |==================              |
    2441.734     1140     993.8       54    SwPowerCap   |===================             |
    2492.854     1140     993.8       54    SwPowerCap   |===================             |
    2543.612     1140     994.3       54    SwPowerCap   |===================             |
    2594.712     1140     994.3       54    SwPowerCap   |===================             |
    2645.473     1170     994.6       55    SwPowerCap   |===================             |
    2696.538     1170     994.6       55    SwPowerCap   |===================             |
    2747.269     1132     995.9       55    SwPowerCap   |==================              |
    2798.141     1132     995.9       55    SwPowerCap   |==================              |
    2848.898     1125     995.1       54    SwPowerCap   |==================              |
    2899.777     1125     995.1       54    SwPowerCap   |==================              |
    2950.686     1117     995.5       54    SwPowerCap   |==================              |
    3001.684     1117     995.5       54    SwPowerCap   |==================              |
    3053.400     1170     994.6       54    SwPowerCap   |===================             |
    3104.419     1170     994.6       54    SwPowerCap   |===================             |
    3155.133     1192     995.2       55    SwPowerCap   |===================             |
    3206.180     1192     995.2       55    SwPowerCap   |===================             |
    3256.891     1125     995.7       55    SwPowerCap   |==================              |
    3307.950     1125     995.7       55    SwPowerCap   |==================              |
    3358.674     1200     994.4       55    SwPowerCap   |====================            |
    3409.676     1200     994.4       55    SwPowerCap   |====================            |
    3460.373     1155     995.2       55    SwPowerCap   |===================             |
    3511.457     1170     995.2       55    SwPowerCap   |===================             |
    3562.233     1170     995.2       55    SwPowerCap   |===================             |
    3613.223     1125     996.3       55    SwPowerCap   |==================              |
    3663.978     1125     996.3       55    SwPowerCap   |==================              |
    3714.982     1170     993.6       55    SwPowerCap   |===================             |
    3765.729     1170     993.6       55    SwPowerCap   |===================             |
    3816.585     1200     997.2       55    SwPowerCap   |====================            |
    3867.322     1200     997.2       55    SwPowerCap   |====================            |
    3918.302     1200     999.1       55    SwPowerCap   |====================            |
    3969.144     1200     999.1       55    SwPowerCap   |====================            |
Average Runtime: 1611.29 us
Average Throughput: 1364.76 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3969.373 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3890 J (avg 980.1 W over window)
SM Clock: avg 1303.7 MHz sd 136.1 MHz min 1162 MHz max 1965 MHz
Power: avg 895.1 W min 269.118 W max 1023.49 W
Temp: avg 65.5 C min 53 C max 68 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.177     1965     269.1       53          none   |================================|
      51.614     1965     299.7       53          none   |================================|
     102.449     1965     299.7       53          none   |================================|
     153.311     1395     387.6       61    SwPowerCap   |=======================         |
     204.055     1395     387.6       61    SwPowerCap   |=======================         |
     255.091     1320     464.0       62    SwPowerCap   |=====================           |
     305.947     1320     464.0       62    SwPowerCap   |=====================           |
     356.728     1312     541.1       64    SwPowerCap   |=====================           |
     407.563     1312     541.1       64    SwPowerCap   |=====================           |
     458.310     1320     621.5       65    SwPowerCap   |=====================           |
     509.115     1320     621.5       65    SwPowerCap   |=====================           |
     559.889     1162     686.6       64    SwPowerCap   |===================             |
     610.751     1162     686.6       64    SwPowerCap   |===================             |
     661.576     1312     757.7       65    SwPowerCap   |=====================           |
     712.451     1312     757.7       65    SwPowerCap   |=====================           |
     763.304     1260     831.4       66    SwPowerCap   |=====================           |
     814.181     1260     831.4       66    SwPowerCap   |=====================           |
     865.044     1275     903.5       65    SwPowerCap   |=====================           |
     915.909     1275     903.5       65    SwPowerCap   |=====================           |
     966.805     1267     963.2       66    SwPowerCap   |=====================           |
    1017.662     1267     963.2       66    SwPowerCap   |=====================           |
    1068.487     1282    1023.5       66    SwPowerCap   |=====================           |
    1119.275     1282    1023.5       66    SwPowerCap   |=====================           |
    1170.118     1267    1003.8       66    SwPowerCap   |=====================           |
    1220.882     1267    1003.8       66    SwPowerCap   |=====================           |
    1271.744     1290     998.3       66    SwPowerCap   |=====================           |
    1322.556     1290     998.3       66    SwPowerCap   |=====================           |
    1373.361     1267     991.4       66    SwPowerCap   |=====================           |
    1424.184     1267     991.4       66    SwPowerCap   |=====================           |
    1474.921     1267     987.7       66    SwPowerCap   |=====================           |
    1525.740     1267     987.7       66    SwPowerCap   |=====================           |
    1576.487     1275     989.3       66    SwPowerCap   |=====================           |
    1627.301     1275     989.3       66    SwPowerCap   |=====================           |
    1678.126     1282     992.0       66    SwPowerCap   |=====================           |
    1728.977     1282     992.0       66    SwPowerCap   |=====================           |
    1779.787     1267     991.0       66    SwPowerCap   |=====================           |
    1830.597     1267     991.0       66    SwPowerCap   |=====================           |
    1881.430     1252     990.6       66    SwPowerCap   |====================            |
    1932.259     1252     990.6       66    SwPowerCap   |====================            |
    1983.070     1260     990.3       66    SwPowerCap   |=====================           |
    2033.928     1260     990.3       66    SwPowerCap   |=====================           |
    2084.745     1282     990.5       66    SwPowerCap   |=====================           |
    2135.494     1282     990.5       66    SwPowerCap   |=====================           |
    2186.301     1275     991.1       66    SwPowerCap   |=====================           |
    2237.116     1275     991.1       66    SwPowerCap   |=====================           |
    2287.852     1267     991.7       67    SwPowerCap   |=====================           |
    2338.613     1267     991.7       67    SwPowerCap   |=====================           |
    2390.433     1252     994.5       67    SwPowerCap   |====================            |
    2442.397     1252     994.5       67    SwPowerCap   |====================            |
    2493.178     1252     994.3       66    SwPowerCap   |====================            |
    2544.193     1252     994.3       66    SwPowerCap   |====================            |
    2594.978     1260     994.4       66    SwPowerCap   |=====================           |
    2646.062     1275     994.4       66    SwPowerCap   |=====================           |
    2696.834     1275     993.2       66    SwPowerCap   |=====================           |
    2747.922     1282     992.3       67    SwPowerCap   |=====================           |
    2798.694     1282     992.3       67    SwPowerCap   |=====================           |
    2849.670     1252     992.9       67    SwPowerCap   |====================            |
    2900.444     1252     992.9       67    SwPowerCap   |====================            |
    2951.397     1282     992.6       67    SwPowerCap   |=====================           |
    3002.248     1282     992.6       67    SwPowerCap   |=====================           |
    3053.182     1267     993.5       67    SwPowerCap   |=====================           |
    3104.051     1267     993.5       67    SwPowerCap   |=====================           |
    3154.966     1252     993.0       67    SwPowerCap   |====================            |
    3205.929     1252     993.0       67    SwPowerCap   |====================            |
    3256.958     1282     991.3       67    SwPowerCap   |=====================           |
    3307.800     1282     991.3       67    SwPowerCap   |=====================           |
    3358.635     1282     992.0       67    SwPowerCap   |=====================           |
    3409.506     1282     992.0       67    SwPowerCap   |=====================           |
    3460.268     1267     991.8       67    SwPowerCap   |=====================           |
    3511.189     1267     991.8       67    SwPowerCap   |=====================           |
    3562.041     1275     991.1       67    SwPowerCap   |=====================           |
    3612.991     1275     991.1       67    SwPowerCap   |=====================           |
    3663.885     1282     991.0       67    SwPowerCap   |=====================           |
    3714.768     1282     991.0       67    SwPowerCap   |=====================           |
    3765.712     1305     991.4       67    SwPowerCap   |=====================           |
    3816.652     1305     991.4       67    SwPowerCap   |=====================           |
    3867.574     1305     994.6       68    SwPowerCap   |=====================           |
    3918.543     1305     994.6       68    SwPowerCap   |=====================           |
Average Runtime: 1590.31 us
Average Throughput: 1382.76 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 3970.702 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3950 J (avg 994.9 W over window)
SM Clock: avg 1309.3 MHz sd 136.9 MHz min 1252 MHz max 1965 MHz
Power: avg 893.2 W min 257.41 W max 1023.27 W
Temp: avg 59.4 C min 46 C max 61 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.117     1965     257.4       46          none   |================================|
      52.341     1965     270.7       46          none   |================================|
     103.258     1965     270.7       46          none   |================================|
     154.149     1492     361.1       55          none   |========================        |
     205.050     1492     361.1       55          none   |========================        |
     256.089     1312     440.2       57    SwPowerCap   |=====================           |
     307.004     1312     440.2       57    SwPowerCap   |=====================           |
     357.955     1335     516.4       58    SwPowerCap   |======================          |
     408.879     1335     516.4       58    SwPowerCap   |======================          |
     459.738     1312     595.5       59    SwPowerCap   |=====================           |
     510.656     1312     595.5       59    SwPowerCap   |=====================           |
     561.417     1320     671.0       59    SwPowerCap   |=====================           |
     612.316     1320     671.0       59    SwPowerCap   |=====================           |
     663.140     1282     740.9       59    SwPowerCap   |=====================           |
     713.993     1282     740.9       59    SwPowerCap   |=====================           |
     764.871     1252     813.7       59    SwPowerCap   |====================            |
     815.747     1252     813.7       59    SwPowerCap   |====================            |
     866.683     1267     887.9       59    SwPowerCap   |=====================           |
     917.490     1267     887.9       59    SwPowerCap   |=====================           |
     968.386     1275     948.9       59    SwPowerCap   |=====================           |
    1019.229     1275     948.9       59    SwPowerCap   |=====================           |
    1070.051     1320    1023.3       60    SwPowerCap   |=====================           |
    1120.958     1320    1023.3       60    SwPowerCap   |=====================           |
    1171.689     1282    1007.8       60    SwPowerCap   |=====================           |
    1222.623     1282    1007.8       60    SwPowerCap   |=====================           |
    1273.492     1267    1005.2       60    SwPowerCap   |=====================           |
    1324.477     1267    1005.2       60    SwPowerCap   |=====================           |
    1375.255     1275    1001.7       60    SwPowerCap   |=====================           |
    1426.141     1275    1001.7       60    SwPowerCap   |=====================           |
    1476.880     1267     997.0       60    SwPowerCap   |=====================           |
    1527.642     1267     997.0       60    SwPowerCap   |=====================           |
    1578.480     1267     993.7       60    SwPowerCap   |=====================           |
    1629.367     1267     993.7       60    SwPowerCap   |=====================           |
    1680.282     1267     995.7       60    SwPowerCap   |=====================           |
    1731.247     1267     995.7       60    SwPowerCap   |=====================           |
    1782.073     1267     997.3       60    SwPowerCap   |=====================           |
    1833.017     1267     997.3       60    SwPowerCap   |=====================           |
    1883.821     1267     997.0       60    SwPowerCap   |=====================           |
    1934.746     1267     997.0       60    SwPowerCap   |=====================           |
    1986.605     1267     996.6       60    SwPowerCap   |=====================           |
    2037.580     1267     996.1       60    SwPowerCap   |=====================           |
    2088.480     1267     996.1       60    SwPowerCap   |=====================           |
    2139.384     1267     995.7       60    SwPowerCap   |=====================           |
    2190.251     1267     995.7       60    SwPowerCap   |=====================           |
    2241.124     1267     995.6       60    SwPowerCap   |=====================           |
    2292.120     1267     995.6       60    SwPowerCap   |=====================           |
    2343.014     1267     995.5       60    SwPowerCap   |=====================           |
    2393.866     1267     995.5       60    SwPowerCap   |=====================           |
    2444.711     1267     995.6       60    SwPowerCap   |=====================           |
    2495.575     1267     995.6       60    SwPowerCap   |=====================           |
    2546.380     1267     995.3       60    SwPowerCap   |=====================           |
    2597.272     1267     995.3       60    SwPowerCap   |=====================           |
    2648.146     1267     995.8       61    SwPowerCap   |=====================           |
    2699.059     1267     995.8       61    SwPowerCap   |=====================           |
    2750.028     1267     995.5       61    SwPowerCap   |=====================           |
    2800.878     1267     995.5       61    SwPowerCap   |=====================           |
    2851.876     1282     995.9       61    SwPowerCap   |=====================           |
    2902.675     1282     995.9       61    SwPowerCap   |=====================           |
    2953.562     1320     997.3       61    SwPowerCap   |=====================           |
    3004.396     1320     997.3       61    SwPowerCap   |=====================           |
    3055.375     1252     998.5       61    SwPowerCap   |====================            |
    3106.290     1252     998.5       61    SwPowerCap   |====================            |
    3157.200     1297     998.7       61    SwPowerCap   |=====================           |
    3208.128     1297     998.7       61    SwPowerCap   |=====================           |
    3258.183     1252     998.2       61    SwPowerCap   |====================            |
    3309.131     1252     998.2       61    SwPowerCap   |====================            |
    3360.078     1267     998.2       61    SwPowerCap   |=====================           |
    3410.976     1267     998.2       61    SwPowerCap   |=====================           |
    3461.818     1267     998.3       61    SwPowerCap   |=====================           |
    3512.746     1267     998.3       61    SwPowerCap   |=====================           |
    3563.510     1267     998.4       61    SwPowerCap   |=====================           |
    3614.407     1267     998.4       61    SwPowerCap   |=====================           |
    3665.266     1275     997.8       61    SwPowerCap   |=====================           |
    3716.190     1275     997.8       61    SwPowerCap   |=====================           |
    3767.158     1267     998.2       61    SwPowerCap   |=====================           |
    3817.998     1267     998.2       61    SwPowerCap   |=====================           |
    3868.897     1275     998.0       61    SwPowerCap   |=====================           |
    3919.716     1275     998.0       61    SwPowerCap   |=====================           |
Average Runtime: 1595.06 us
Average Throughput: 1378.65 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3912.806 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3880 J (avg 991.7 W over window)
SM Clock: avg 1275.4 MHz sd 140.4 MHz min 1207 MHz max 1965 MHz
Power: avg 885.2 W min 243.585 W max 1009.08 W
Temp: avg 48.5 C min 35 C max 50 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.113     1965     243.6       35          none   |================================|
      51.792     1965     253.3       35          none   |================================|
     102.482     1965     253.3       35          none   |================================|
     153.343     1237     348.1       44    SwPowerCap   |====================            |
     204.080     1237     348.1       44    SwPowerCap   |====================            |
     254.833     1267     423.2       45    SwPowerCap   |=====================           |
     305.635     1267     423.2       45    SwPowerCap   |=====================           |
     356.349     1305     504.8       47    SwPowerCap   |=====================           |
     407.174     1305     504.8       47    SwPowerCap   |=====================           |
     457.857     1305     580.8       47    SwPowerCap   |=====================           |
     508.843     1305     580.8       47    SwPowerCap   |=====================           |
     559.519     1237     658.5       47    SwPowerCap   |====================            |
     610.483     1237     658.5       47    SwPowerCap   |====================            |
     661.160     1237     731.0       48    SwPowerCap   |====================            |
     712.090     1237     731.0       48    SwPowerCap   |====================            |
     762.767     1237     801.5       48    SwPowerCap   |====================            |
     813.716     1237     801.5       48    SwPowerCap   |====================            |
     864.389     1237     888.4       48    SwPowerCap   |====================            |
     915.347     1237     888.4       48    SwPowerCap   |====================            |
     966.023     1237     962.3       48    SwPowerCap   |====================            |
    1016.965     1237     962.3       48    SwPowerCap   |====================            |
    1067.634     1237    1009.1       49    SwPowerCap   |====================            |
    1118.453     1237    1009.1       49    SwPowerCap   |====================            |
    1169.150     1275     998.1       49    SwPowerCap   |=====================           |
    1219.903     1275     998.1       49    SwPowerCap   |=====================           |
    1270.648     1245     997.7       49    SwPowerCap   |====================            |
    1321.336     1245     997.7       49    SwPowerCap   |====================            |
    1372.157     1222     991.4       49    SwPowerCap   |====================            |
    1422.923     1222     991.4       49    SwPowerCap   |====================            |
    1473.715     1275     989.7       49    SwPowerCap   |=====================           |
    1524.681     1275     989.7       49    SwPowerCap   |=====================           |
    1575.520     1207     987.9       49    SwPowerCap   |====================            |
    1626.344     1237     987.9       49    SwPowerCap   |====================            |
    1677.161     1237     991.1       49    SwPowerCap   |====================            |
    1728.013     1245     991.1       49    SwPowerCap   |====================            |
    1778.821     1245     993.3       50    SwPowerCap   |====================            |
    1829.623     1237     995.1       50    SwPowerCap   |====================            |
    1880.441     1237     995.1       50    SwPowerCap   |====================            |
    1931.286     1237     995.5       49    SwPowerCap   |====================            |
    1982.027     1237     995.5       49    SwPowerCap   |====================            |
    2032.838     1245     995.7       50    SwPowerCap   |====================            |
    2083.527     1245     995.7       50    SwPowerCap   |====================            |
    2134.353     1245     996.0       50    SwPowerCap   |====================            |
    2185.082     1245     996.0       50    SwPowerCap   |====================            |
    2235.831     1275     994.6       50    SwPowerCap   |=====================           |
    2286.655     1275     994.6       50    SwPowerCap   |=====================           |
    2337.335     1237     993.2       50    SwPowerCap   |====================            |
    2388.142     1237     993.2       50    SwPowerCap   |====================            |
    2438.933     1245     992.6       50    SwPowerCap   |====================            |
    2489.776     1245     992.6       50    SwPowerCap   |====================            |
    2540.729     1267     992.9       50    SwPowerCap   |=====================           |
    2591.539     1267     992.9       50    SwPowerCap   |=====================           |
    2642.375     1237     992.0       50    SwPowerCap   |====================            |
    2693.224     1237     992.0       50    SwPowerCap   |====================            |
    2744.062     1237     990.4       50    SwPowerCap   |====================            |
    2794.863     1237     990.4       50    SwPowerCap   |====================            |
    2845.715     1252     989.4       50    SwPowerCap   |====================            |
    2896.523     1252     989.4       50    SwPowerCap   |====================            |
    2947.326     1207     989.9       50    SwPowerCap   |====================            |
    2998.079     1207     989.9       50    SwPowerCap   |====================            |
    3048.905     1237     990.3       50    SwPowerCap   |====================            |
    3099.604     1237     990.3       50    SwPowerCap   |====================            |
    3150.414     1275     991.0       50    SwPowerCap   |=====================           |
    3201.192     1275     991.0       50    SwPowerCap   |=====================           |
    3251.956     1237     991.4       50    SwPowerCap   |====================            |
    3302.757     1237     991.4       50    SwPowerCap   |====================            |
    3353.502     1282     991.4       50    SwPowerCap   |=====================           |
    3404.352     1282     991.4       50    SwPowerCap   |=====================           |
    3455.076     1237     991.6       50    SwPowerCap   |====================            |
    3506.074     1237     991.6       50    SwPowerCap   |====================            |
    3557.014     1237     990.9       50    SwPowerCap   |====================            |
    3607.839     1237     990.9       50    SwPowerCap   |====================            |
    3658.648     1237     992.1       50    SwPowerCap   |====================            |
    3709.474     1237     992.1       50    SwPowerCap   |====================            |
    3760.301     1237     991.7       50    SwPowerCap   |====================            |
    3811.137     1237     991.7       50    SwPowerCap   |====================            |
    3861.957     1237     991.7       50    SwPowerCap   |====================            |
Average Runtime: 1567.86 us
Average Throughput: 1402.56 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3920.202 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3877 J (avg 989.1 W over window)
SM Clock: avg 1310.6 MHz sd 114.7 MHz min 1200 MHz max 1965 MHz
Power: avg 891.7 W min 250.926 W max 1018.97 W
Temp: avg 55.2 C min 42 C max 57 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.133     1965     250.9       42          none   |================================|
      51.975     1807     282.8       42          none   |=============================   |
     102.744     1807     282.8       42          none   |=============================   |
     153.674     1380     368.0       50    SwPowerCap   |======================          |
     204.503     1380     368.0       50    SwPowerCap   |======================          |
     255.421     1312     447.3       52    SwPowerCap   |=====================           |
     306.364     1312     447.3       52    SwPowerCap   |=====================           |
     357.300     1327     526.8       53    SwPowerCap   |======================          |
     408.198     1327     526.8       53    SwPowerCap   |======================          |
     459.073     1327     607.0       54    SwPowerCap   |======================          |
     510.110     1327     607.0       54    SwPowerCap   |======================          |
     561.047     1200     679.3       55    SwPowerCap   |====================            |
     611.960     1200     679.3       55    SwPowerCap   |====================            |
     662.821     1230     750.4       54    SwPowerCap   |====================            |
     713.744     1230     750.4       54    SwPowerCap   |====================            |
     764.594     1282     822.3       55    SwPowerCap   |=====================           |
     815.544     1282     822.3       55    SwPowerCap   |=====================           |
     866.402     1290     896.5       55    SwPowerCap   |=====================           |
     917.299     1290     896.5       55    SwPowerCap   |=====================           |
     968.245     1290     957.4       55    SwPowerCap   |=====================           |
    1019.090     1290     957.4       55    SwPowerCap   |=====================           |
    1069.991     1275    1019.0       56    SwPowerCap   |=====================           |
    1120.782     1275    1019.0       56    SwPowerCap   |=====================           |
    1171.708     1290    1002.7       56    SwPowerCap   |=====================           |
    1222.545     1290    1002.7       56    SwPowerCap   |=====================           |
    1273.422     1290     997.5       56    SwPowerCap   |=====================           |
    1324.358     1290     997.5       56    SwPowerCap   |=====================           |
    1375.301     1290     995.3       56    SwPowerCap   |=====================           |
    1426.191     1290     995.3       56    SwPowerCap   |=====================           |
    1477.231     1290     990.7       56    SwPowerCap   |=====================           |
    1528.115     1290     990.7       56    SwPowerCap   |=====================           |
    1579.038     1275     988.9       56    SwPowerCap   |=====================           |
    1629.932     1275     988.9       56    SwPowerCap   |=====================           |
    1680.729     1305     993.7       56    SwPowerCap   |=====================           |
    1731.640     1305     993.7       56    SwPowerCap   |=====================           |
    1782.422     1312     994.9       56    SwPowerCap   |=====================           |
    1833.364     1312     994.9       56    SwPowerCap   |=====================           |
    1884.214     1320     994.9       56    SwPowerCap   |=====================           |
    1935.147     1320     994.9       56    SwPowerCap   |=====================           |
    1986.114     1275     994.5       56    SwPowerCap   |=====================           |
    2036.959     1275     994.5       56    SwPowerCap   |=====================           |
    2087.874     1290     994.1       56    SwPowerCap   |=====================           |
    2138.691     1290     994.1       56    SwPowerCap   |=====================           |
    2189.621     1297     994.9       56    SwPowerCap   |=====================           |
    2240.476     1297     994.9       56    SwPowerCap   |=====================           |
    2291.418     1275     996.2       57    SwPowerCap   |=====================           |
    2342.298     1275     996.2       57    SwPowerCap   |=====================           |
    2393.178     1275     993.9       56    SwPowerCap   |=====================           |
    2444.084     1275     993.9       56    SwPowerCap   |=====================           |
    2495.165     1275     993.9       56    SwPowerCap   |=====================           |
    2546.056     1275     993.9       56    SwPowerCap   |=====================           |
    2596.949     1275     994.1       56    SwPowerCap   |=====================           |
    2647.810     1290     994.1       56    SwPowerCap   |=====================           |
    2698.693     1290     994.1       56    SwPowerCap   |=====================           |
    2749.637     1290     994.4       57    SwPowerCap   |=====================           |
    2800.426     1290     994.4       57    SwPowerCap   |=====================           |
    2851.348     1305     994.1       57    SwPowerCap   |=====================           |
    2902.229     1305     994.1       57    SwPowerCap   |=====================           |
    2953.126     1275     992.6       57    SwPowerCap   |=====================           |
    3004.021     1275     992.6       57    SwPowerCap   |=====================           |
    3054.894     1275     992.4       57    SwPowerCap   |=====================           |
    3105.813     1275     992.4       57    SwPowerCap   |=====================           |
    3156.617     1275     992.9       57    SwPowerCap   |=====================           |
    3207.571     1275     992.9       57    SwPowerCap   |=====================           |
    3258.413     1275     991.7       57    SwPowerCap   |=====================           |
    3309.359     1275     991.7       57    SwPowerCap   |=====================           |
    3360.251     1305     993.6       57    SwPowerCap   |=====================           |
    3411.193     1305     993.6       57    SwPowerCap   |=====================           |
    3462.240     1275     994.9       57    SwPowerCap   |=====================           |
    3513.179     1275     994.9       57    SwPowerCap   |=====================           |
    3564.058     1290     995.0       57    SwPowerCap   |=====================           |
    3614.930     1290     995.0       57    SwPowerCap   |=====================           |
    3665.859     1290     995.1       57    SwPowerCap   |=====================           |
    3716.760     1290     995.1       57    SwPowerCap   |=====================           |
    3767.676     1275     994.8       57    SwPowerCap   |=====================           |
    3818.416     1275     994.8       57    SwPowerCap   |=====================           |
    3869.305     1275     995.2       57    SwPowerCap   |=====================           |
Average Runtime: 1569.12 us
Average Throughput: 1401.43 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 3964.459 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3922 J (avg 989.5 W over window)
SM Clock: avg 1250.0 MHz sd 170.3 MHz min 1110 MHz max 1965 MHz
Power: avg 888.0 W min 248.499 W max 1007.21 W
Temp: avg 50.3 C min 37 C max 52 C
Throttle: SwPowerCap
Stopping app - local entrypoint completed.

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.139     1965     248.5       37          none   |================================|
      51.890     1965     248.5       37          none   |================================|
     102.721     1965     308.8       37          none   |================================|
     153.544     1965     308.8       37          none   |================================|
     204.494     1297     386.5       47    SwPowerCap   |=====================           |
     255.272     1297     386.5       47    SwPowerCap   |=====================           |
     306.096     1297     464.8       48    SwPowerCap   |=====================           |
     356.910     1297     464.8       48    SwPowerCap   |=====================           |
     407.721     1305     544.1       49    SwPowerCap   |=====================           |
     458.539     1305     544.1       49    SwPowerCap   |=====================           |
     509.375     1162     619.8       49    SwPowerCap   |===================             |
     560.175     1162     619.8       49    SwPowerCap   |===================             |
     610.994     1110     690.7       49    SwPowerCap   |==================              |
     661.780     1110     690.7       49    SwPowerCap   |==================              |
     712.603     1230     763.9       49    SwPowerCap   |====================            |
     763.294     1230     763.9       49    SwPowerCap   |====================            |
     814.026     1185     827.3       50    SwPowerCap   |===================             |
     864.809     1185     827.3       50    SwPowerCap   |===================             |
     915.532     1200     914.3       50    SwPowerCap   |====================            |
     966.359     1200     914.3       50    SwPowerCap   |====================            |
    1017.116     1230     989.2       51    SwPowerCap   |====================            |
    1067.986     1230     989.2       51    SwPowerCap   |====================            |
    1118.784     1237    1007.2       51    SwPowerCap   |====================            |
    1169.741     1237    1007.2       51    SwPowerCap   |====================            |
    1220.593     1192    1002.3       51    SwPowerCap   |===================             |
    1271.466     1192    1002.3       51    SwPowerCap   |===================             |
    1322.295     1185     999.0       51    SwPowerCap   |===================             |
    1373.216     1185     999.0       51    SwPowerCap   |===================             |
    1424.055     1185     996.2       51    SwPowerCap   |===================             |
    1474.890     1185     996.2       51    SwPowerCap   |===================             |
    1525.722     1237     989.4       51    SwPowerCap   |====================            |
    1576.606     1237     989.4       51    SwPowerCap   |====================            |
    1627.426     1237     993.8       51    SwPowerCap   |====================            |
    1678.221     1237     993.8       51    SwPowerCap   |====================            |
    1729.036     1237     995.1       51    SwPowerCap   |====================            |
    1779.731     1237     995.1       51    SwPowerCap   |====================            |
    1830.540     1237     992.8       51    SwPowerCap   |====================            |
    1881.339     1237     992.5       51    SwPowerCap   |====================            |
    1932.061     1237     992.5       51    SwPowerCap   |====================            |
    1982.939     1170     993.5       52    SwPowerCap   |===================             |
    2033.722     1170     993.5       52    SwPowerCap   |===================             |
    2084.611     1192     992.8       51    SwPowerCap   |===================             |
    2135.468     1192     992.8       51    SwPowerCap   |===================             |
    2186.389     1200     992.2       51    SwPowerCap   |====================            |
    2237.244     1200     992.2       51    SwPowerCap   |====================            |
    2288.092     1200     991.5       52    SwPowerCap   |====================            |
    2338.908     1200     991.5       52    SwPowerCap   |====================            |
    2389.790     1215     991.1       52    SwPowerCap   |====================            |
    2440.642     1215     991.1       52    SwPowerCap   |====================            |
    2491.495     1185     993.3       52    SwPowerCap   |===================             |
    2542.356     1185     993.3       52    SwPowerCap   |===================             |
    2593.200     1222     993.4       52    SwPowerCap   |====================            |
    2644.039     1222     993.4       52    SwPowerCap   |====================            |
    2694.794     1237     993.0       52    SwPowerCap   |====================            |
    2745.646     1237     993.0       52    SwPowerCap   |====================            |
    2796.385     1237     994.4       52    SwPowerCap   |====================            |
    2847.159     1237     994.4       52    SwPowerCap   |====================            |
    2897.922     1192     995.6       52    SwPowerCap   |===================             |
    2948.616     1192     995.6       52    SwPowerCap   |===================             |
    2999.408     1200     994.3       52    SwPowerCap   |====================            |
    3050.143     1200     994.3       52    SwPowerCap   |====================            |
    3100.947     1185     994.0       52    SwPowerCap   |===================             |
    3151.788     1185     994.0       52    SwPowerCap   |===================             |
    3202.638     1222     994.8       52    SwPowerCap   |====================            |
    3253.470     1222     994.8       52    SwPowerCap   |====================            |
    3304.281     1177     996.6       52    SwPowerCap   |===================             |
    3355.176     1177     996.6       52    SwPowerCap   |===================             |
    3406.031     1222     997.4       52    SwPowerCap   |====================            |
    3456.855     1222     997.4       52    SwPowerCap   |====================            |
    3507.726     1237     998.2       52    SwPowerCap   |====================            |
    3558.559     1237     998.2       52    SwPowerCap   |====================            |
    3609.366     1177     999.0       52    SwPowerCap   |===================             |
    3660.182     1177     999.0       52    SwPowerCap   |===================             |
    3711.016     1185     998.7       52    SwPowerCap   |===================             |
    3761.786     1185     998.7       52    SwPowerCap   |===================             |
    3812.554     1177     998.4       52    SwPowerCap   |===================             |
    3863.233     1177     998.4       52    SwPowerCap   |===================             |
    3913.983     1215     996.0       52    SwPowerCap   |====================            |
Average Runtime: 1581.19 us
Average Throughput: 1390.74 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
Window: 3969.716 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3922 J (avg 988.1 W over window)
SM Clock: avg 1313.0 MHz sd 109.7 MHz min 1162 MHz max 1965 MHz
Power: avg 887.5 W min 268.498 W max 996.208 W
Temp: avg 62.6 C min 50 C max 64 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.192     1965     268.5       50          none   |================================|
      52.007     1965     268.5       50          none   |================================|
     102.730     1380     337.0       55    SwPowerCap   |======================          |
     153.765     1380     337.0       55    SwPowerCap   |======================          |
     204.554     1297     401.8       59    SwPowerCap   |=====================           |
     255.428     1297     401.8       59    SwPowerCap   |=====================           |
     306.403     1335     492.6       60    SwPowerCap   |======================          |
     357.316     1335     492.6       60    SwPowerCap   |======================          |
     408.239     1350     568.3       62    SwPowerCap   |======================          |
     459.021     1350     568.3       62    SwPowerCap   |======================          |
     509.979     1162     645.1       62    SwPowerCap   |===================             |
     560.858     1162     645.1       62    SwPowerCap   |===================             |
     611.854     1245     717.4       62    SwPowerCap   |====================            |
     662.595     1245     717.4       62    SwPowerCap   |====================            |
     713.571     1267     775.3       62    SwPowerCap   |=====================           |
     764.342     1267     775.3       62    SwPowerCap   |=====================           |
     815.228     1297     846.5       62    SwPowerCap   |=====================           |
     865.991     1297     846.5       62    SwPowerCap   |=====================           |
     916.891     1297     920.9       63    SwPowerCap   |=====================           |
     967.659     1297     920.9       63    SwPowerCap   |=====================           |
    1018.574     1297     992.7       63    SwPowerCap   |=====================           |
    1069.340     1297     992.7       63    SwPowerCap   |=====================           |
    1120.303     1297     996.2       63    SwPowerCap   |=====================           |
    1171.100     1297     996.2       63    SwPowerCap   |=====================           |
    1222.099     1297     995.9       63    SwPowerCap   |=====================           |
    1272.876     1297     995.9       63    SwPowerCap   |=====================           |
    1323.962     1297     990.3       63    SwPowerCap   |=====================           |
    1374.740     1297     990.3       63    SwPowerCap   |=====================           |
    1425.742     1297     983.9       63    SwPowerCap   |=====================           |
    1476.472     1297     983.9       63    SwPowerCap   |=====================           |
    1527.486     1297     981.0       63    SwPowerCap   |=====================           |
    1578.443     1297     981.0       63    SwPowerCap   |=====================           |
    1629.500     1297     988.3       63    SwPowerCap   |=====================           |
    1680.277     1297     988.3       63    SwPowerCap   |=====================           |
    1731.219     1297     989.3       63    SwPowerCap   |=====================           |
    1781.965     1297     989.3       63    SwPowerCap   |=====================           |
    1832.863     1297     990.2       63    SwPowerCap   |=====================           |
    1883.597     1297     990.2       63    SwPowerCap   |=====================           |
    1934.505     1297     990.3       63    SwPowerCap   |=====================           |
    1985.284     1297     990.3       63    SwPowerCap   |=====================           |
    2036.240     1297     988.9       64    SwPowerCap   |=====================           |
    2087.005     1297     988.9       64    SwPowerCap   |=====================           |
    2138.017     1297     988.7       64    SwPowerCap   |=====================           |
    2188.784     1297     988.7       64    SwPowerCap   |=====================           |
    2239.799     1297     988.5       64    SwPowerCap   |=====================           |
    2290.560     1297     988.5       64    SwPowerCap   |=====================           |
    2341.607     1297     987.7       64    SwPowerCap   |=====================           |
    2392.340     1297     987.3       64    SwPowerCap   |=====================           |
    2443.421     1297     987.3       64    SwPowerCap   |=====================           |
    2494.193     1297     987.1       64    SwPowerCap   |=====================           |
    2544.230     1297     987.1       64    SwPowerCap   |=====================           |
    2594.998     1297     987.0       64    SwPowerCap   |=====================           |
    2645.975     1297     987.0       64    SwPowerCap   |=====================           |
    2696.724     1297     986.7       64    SwPowerCap   |=====================           |
    2747.708     1297     986.7       64    SwPowerCap   |=====================           |
    2798.469     1297     985.9       64    SwPowerCap   |=====================           |
    2849.475     1297     985.9       64    SwPowerCap   |=====================           |
    2900.218     1297     985.1       64    SwPowerCap   |=====================           |
    2951.173     1297     985.1       64    SwPowerCap   |=====================           |
    3001.930     1297     984.9       64    SwPowerCap   |=====================           |
    3052.836     1297     984.9       64    SwPowerCap   |=====================           |
    3103.605     1297     984.8       64    SwPowerCap   |=====================           |
    3154.565     1297     984.8       64    SwPowerCap   |=====================           |
    3205.348     1297     984.8       64    SwPowerCap   |=====================           |
    3256.338     1297     984.8       64    SwPowerCap   |=====================           |
    3307.092     1297     985.4       64    SwPowerCap   |=====================           |
    3358.156     1297     985.4       64    SwPowerCap   |=====================           |
    3408.924     1297     985.7       64    SwPowerCap   |=====================           |
    3459.952     1297     985.7       64    SwPowerCap   |=====================           |
    3510.723     1297     985.5       64    SwPowerCap   |=====================           |
    3560.897     1297     985.5       64    SwPowerCap   |=====================           |
    3611.674     1297     985.5       64    SwPowerCap   |=====================           |
    3662.737     1297     985.5       64    SwPowerCap   |=====================           |
    3713.460     1297     985.8       64    SwPowerCap   |=====================           |
    3764.450     1297     985.8       64    SwPowerCap   |=====================           |
    3815.215     1297     985.8       64    SwPowerCap   |=====================           |
    3866.168     1297     985.8       64    SwPowerCap   |=====================           |
    3916.924     1297     985.9       64    SwPowerCap   |=====================           |
Average Runtime: 1577.4 us
Average Throughput: 1394.08 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 4021.694 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3985 J (avg 991.0 W over window)
SM Clock: avg 1286.0 MHz sd 141.5 MHz min 1102 MHz max 1965 MHz
Power: avg 892.4 W min 266.185 W max 1016.98 W
Temp: avg 65.8 C min 53 C max 68 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.103     1965     266.2       53          none   |================================|
      51.080     1965     275.1       53          none   |================================|
     101.946     1965     275.1       53          none   |================================|
     152.800     1372     373.5       61    SwPowerCap   |======================          |
     203.644     1372     373.5       61    SwPowerCap   |======================          |
     254.450     1372     448.6       63    SwPowerCap   |======================          |
     305.298     1372     448.6       63    SwPowerCap   |======================          |
     356.183     1335     528.4       64    SwPowerCap   |======================          |
     407.019     1335     528.4       64    SwPowerCap   |======================          |
     457.895     1282     600.6       65    SwPowerCap   |=====================           |
     508.868     1282     600.6       65    SwPowerCap   |=====================           |
     559.748     1102     663.6       65    SwPowerCap   |==================              |
     610.466     1102     663.6       65    SwPowerCap   |==================              |
     661.329     1215     741.0       65    SwPowerCap   |====================            |
     712.125     1215     741.0       65    SwPowerCap   |====================            |
     762.985     1230     801.6       65    SwPowerCap   |====================            |
     813.774     1230     801.6       65    SwPowerCap   |====================            |
     864.523     1252     885.6       66    SwPowerCap   |====================            |
     915.395     1252     885.6       66    SwPowerCap   |====================            |
     966.104     1297     960.7       66    SwPowerCap   |=====================           |
    1016.918     1297     960.7       66    SwPowerCap   |=====================           |
    1067.715     1260    1017.0       66    SwPowerCap   |=====================           |
    1118.582     1260    1017.0       66    SwPowerCap   |=====================           |
    1169.410     1275    1011.4       66    SwPowerCap   |=====================           |
    1220.248     1275    1011.4       66    SwPowerCap   |=====================           |
    1271.118     1237     999.8       66    SwPowerCap   |====================            |
    1321.965     1237     999.8       66    SwPowerCap   |====================            |
    1374.898     1237     997.7       66    SwPowerCap   |====================            |
    1425.762     1267     990.9       66    SwPowerCap   |=====================           |
    1477.674     1267     990.9       66    SwPowerCap   |=====================           |
    1528.685     1237     990.4       67    SwPowerCap   |====================            |
    1579.598     1237     990.4       67    SwPowerCap   |====================            |
    1630.398     1275     993.5       67    SwPowerCap   |=====================           |
    1681.322     1275     993.5       67    SwPowerCap   |=====================           |
    1732.188     1275     993.8       67    SwPowerCap   |=====================           |
    1783.132     1275     993.8       67    SwPowerCap   |=====================           |
    1834.030     1260     993.4       67    SwPowerCap   |=====================           |
    1884.835     1260     993.4       67    SwPowerCap   |=====================           |
    1936.765     1237     990.2       67    SwPowerCap   |====================            |
    1987.534     1237     990.2       67    SwPowerCap   |====================            |
    2038.467     1237     990.1       67    SwPowerCap   |====================            |
    2089.329     1237     990.1       67    SwPowerCap   |====================            |
    2140.241     1237     990.4       67    SwPowerCap   |====================            |
    2191.172     1237     990.4       67    SwPowerCap   |====================            |
    2242.078     1275     991.8       67    SwPowerCap   |=====================           |
    2292.986     1275     991.8       67    SwPowerCap   |=====================           |
    2343.906     1237     990.8       67    SwPowerCap   |====================            |
    2394.711     1237     990.8       67    SwPowerCap   |====================            |
    2445.647     1237     990.9       67    SwPowerCap   |====================            |
    2496.556     1237     990.9       67    SwPowerCap   |====================            |
    2547.457     1282     990.5       67    SwPowerCap   |=====================           |
    2598.218     1282     990.5       67    SwPowerCap   |=====================           |
    2649.144     1237     990.8       67    SwPowerCap   |====================            |
    2699.913     1237     990.8       67    SwPowerCap   |====================            |
    2750.907     1275     990.4       67    SwPowerCap   |=====================           |
    2801.674     1275     990.4       67    SwPowerCap   |=====================           |
    2852.673     1237     992.0       67    SwPowerCap   |====================            |
    2903.450     1237     992.0       67    SwPowerCap   |====================            |
    2954.327     1275     992.9       67    SwPowerCap   |=====================           |
    3005.097     1275     992.9       67    SwPowerCap   |=====================           |
    3056.047     1237     993.6       67    SwPowerCap   |====================            |
    3106.830     1237     993.6       67    SwPowerCap   |====================            |
    3157.871     1237     994.0       67    SwPowerCap   |====================            |
    3208.634     1237     994.0       67    SwPowerCap   |====================            |
    3259.689     1237     993.5       67    SwPowerCap   |====================            |
    3310.453     1237     993.5       67    SwPowerCap   |====================            |
    3361.529     1290     994.8       67    SwPowerCap   |=====================           |
    3412.301     1290     994.8       67    SwPowerCap   |=====================           |
    3463.325     1275     994.2       68    SwPowerCap   |=====================           |
    3513.359     1275     994.2       68    SwPowerCap   |=====================           |
    3564.322     1237     994.6       67    SwPowerCap   |====================            |
    3615.085     1237     994.6       67    SwPowerCap   |====================            |
    3666.011     1260     994.6       67    SwPowerCap   |=====================           |
    3716.763     1260     994.6       67    SwPowerCap   |=====================           |
    3767.729     1237     995.3       67    SwPowerCap   |====================            |
    3818.510     1237     995.3       67    SwPowerCap   |====================            |
    3869.537     1275     994.5       68    SwPowerCap   |=====================           |
    3920.289     1275     994.5       68    SwPowerCap   |=====================           |
    3971.264     1275     995.5       68    SwPowerCap   |=====================           |
Average Runtime: 1601.26 us
Average Throughput: 1373.31 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
Window: 4100.175 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4060 J (avg 990.2 W over window)
SM Clock: avg 1267.9 MHz sd 144.8 MHz min 1080 MHz max 1965 MHz
Power: avg 891.7 W min 246.408 W max 1016.85 W
Temp: avg 48.9 C min 35 C max 51 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.115     1965     246.4       35          none   |================================|
      51.409     1965     267.9       39          none   |================================|
     102.464     1965     267.9       39          none   |================================|
     153.245     1267     357.3       44    SwPowerCap   |=====================           |
     204.249     1267     357.3       44    SwPowerCap   |=====================           |
     255.015     1260     434.2       45    SwPowerCap   |=====================           |
     305.057     1260     434.2       45    SwPowerCap   |=====================           |
     355.777     1312     513.3       46    SwPowerCap   |=====================           |
     406.815     1312     513.3       46    SwPowerCap   |=====================           |
     457.510     1335     588.3       48    SwPowerCap   |======================          |
     508.498     1335     588.3       48    SwPowerCap   |======================          |
     559.187     1335     656.2       49    SwPowerCap   |======================          |
     610.129     1335     656.2       49    SwPowerCap   |======================          |
     660.909     1080     737.8       47    SwPowerCap   |==================              |
     711.709     1080     737.8       47    SwPowerCap   |==================              |
     762.458     1260     814.9       48    SwPowerCap   |=====================           |
     813.189     1260     814.9       48    SwPowerCap   |=====================           |
     863.976     1230     887.2       48    SwPowerCap   |====================            |
     914.742     1230     887.2       48    SwPowerCap   |====================            |
     965.567     1245     962.6       49    SwPowerCap   |====================            |
    1016.405     1245     962.6       49    SwPowerCap   |====================            |
    1067.256     1222    1016.8       49    SwPowerCap   |====================            |
    1118.063     1222    1016.8       49    SwPowerCap   |====================            |
    1168.957     1192    1002.7       49    SwPowerCap   |===================             |
    1219.773     1192    1002.7       49    SwPowerCap   |===================             |
    1270.790     1222    1003.6       49    SwPowerCap   |====================            |
    1321.622     1222    1003.6       49    SwPowerCap   |====================            |
    1372.462     1237     998.6       49    SwPowerCap   |====================            |
    1423.344     1237     998.6       49    SwPowerCap   |====================            |
    1474.121     1260     994.2       49    SwPowerCap   |=====================           |
    1524.965     1260     994.2       49    SwPowerCap   |=====================           |
    1575.837     1290     987.2       50    SwPowerCap   |=====================           |
    1626.557     1290     987.2       50    SwPowerCap   |=====================           |
    1677.335     1290     992.7       50    SwPowerCap   |=====================           |
    1728.025     1290     992.7       50    SwPowerCap   |=====================           |
    1778.732     1222     989.7       50    SwPowerCap   |====================            |
    1829.431     1222     989.7       50    SwPowerCap   |====================            |
    1880.319     1312     991.4       50    SwPowerCap   |=====================           |
    1931.021     1222     991.4       50    SwPowerCap   |====================            |
    1981.982     1222     991.8       50    SwPowerCap   |====================            |
    2032.711     1222     991.8       50    SwPowerCap   |====================            |
    2083.745     1222     991.4       50    SwPowerCap   |====================            |
    2134.433     1222     991.6       50    SwPowerCap   |====================            |
    2185.426     1222     991.6       50    SwPowerCap   |====================            |
    2236.123     1222     991.5       50    SwPowerCap   |====================            |
    2286.244     1222     991.5       50    SwPowerCap   |====================            |
    2336.898     1215     991.8       50    SwPowerCap   |====================            |
    2387.846     1215     991.8       50    SwPowerCap   |====================            |
    2438.488     1222     992.0       50    SwPowerCap   |====================            |
    2489.396     1222     992.0       50    SwPowerCap   |====================            |
    2540.058     1222     992.5       50    SwPowerCap   |====================            |
    2590.991     1222     992.5       50    SwPowerCap   |====================            |
    2641.630     1207     992.8       50    SwPowerCap   |====================            |
    2692.421     1207     992.8       50    SwPowerCap   |====================            |
    2743.068     1222     992.4       50    SwPowerCap   |====================            |
    2793.746     1222     992.4       50    SwPowerCap   |====================            |
    2844.388     1215     992.3       50    SwPowerCap   |====================            |
    2895.218     1215     992.3       50    SwPowerCap   |====================            |
    2945.874     1207     992.3       50    SwPowerCap   |====================            |
    2996.758     1207     992.3       50    SwPowerCap   |====================            |
    3047.384     1222     992.6       50    SwPowerCap   |====================            |
    3098.340     1222     992.6       50    SwPowerCap   |====================            |
    3148.989     1222     992.5       50    SwPowerCap   |====================            |
    3199.924     1222     992.5       50    SwPowerCap   |====================            |
    3250.704     1260     993.4       50    SwPowerCap   |=====================           |
    3301.795     1260     993.4       50    SwPowerCap   |=====================           |
    3352.446     1335     992.5       51    SwPowerCap   |======================          |
    3403.401     1335     992.5       51    SwPowerCap   |======================          |
    3454.062     1207     995.3       51    SwPowerCap   |====================            |
    3505.023     1207     995.3       51    SwPowerCap   |====================            |
    3555.635     1222     994.3       50    SwPowerCap   |====================            |
    3607.671     1222     994.3       50    SwPowerCap   |====================            |
    3658.369     1282     993.2       51    SwPowerCap   |=====================           |
    3709.186     1282     993.2       51    SwPowerCap   |=====================           |
    3759.880     1260     993.3       51    SwPowerCap   |=====================           |
    3810.587     1260     993.3       51    SwPowerCap   |=====================           |
    3861.272     1222     991.8       51    SwPowerCap   |====================            |
    3912.124     1222     991.8       51    SwPowerCap   |====================            |
    3962.834     1222     991.9       51    SwPowerCap   |====================            |
    4013.842     1222     991.9       51    SwPowerCap   |====================            |
Average Runtime: 1616.37 us
Average Throughput: 1360.47 TFLOP/s
```

</details>
