# bf16 GEMM Sample (Single)

## Square Shapes

### 2048x2048x2048

<details>
<summary>10 runs</summary>

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 363.997 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 366 J (avg 1006.9 W over window)
SM Clock: avg 1797.9 MHz sd 144.9 MHz min 1665 MHz max 1965 MHz
Power: avg 322.4 W min 221.981 W max 435.179 W
Temp: avg 44.4 C min 39 C max 49 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.158     1965     222.0       39          none   |================================|
      51.799     1965     245.2       39          none   |================================|
     102.782     1965     245.2       39          none   |================================|
     153.559     1665     337.1       48    SwPowerCap   |===========================     |
     211.492     1665     337.1       48    SwPowerCap   |===========================     |
     262.396     1680     435.2       49    SwPowerCap   |===========================     |
     313.194     1680     435.2       49    SwPowerCap   |===========================     |
Average Runtime: 16.8915 us
Average Throughput: 1017.07 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 358.330 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 348 J (avg 972.5 W over window)
SM Clock: avg 1870.7 MHz sd 109.0 MHz min 1740 MHz max 1965 MHz
Power: avg 277.6 W min 179.855 W max 419.529 W
Temp: avg 40.9 C min 34 C max 46 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.148     1965     179.9       34          none   |================================|
      52.714     1965     179.9       34          none   |================================|
     103.618     1965     246.0       42          none   |================================|
     154.503     1965     246.0       42          none   |================================|
     205.482     1740     335.9       44    SwPowerCap   |============================    |
     256.441     1740     335.9       44    SwPowerCap   |============================    |
     307.330     1755     419.5       46    SwPowerCap   |=============================   |
Average Runtime: 16.3998 us
Average Throughput: 1047.57 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 359.590 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 362 J (avg 1009.5 W over window)
SM Clock: avg 1803.1 MHz sd 102.4 MHz min 1732 MHz max 1965 MHz
Power: avg 342.0 W min 230.565 W max 486.904 W
Temp: avg 49.9 C min 44 C max 55 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.180     1965     230.6       44          none   |================================|
      54.977     1965     230.6       44          none   |================================|
     105.952     1740     318.6       50    SwPowerCap   |============================    |
     156.824     1740     318.6       50    SwPowerCap   |============================    |
     207.729     1740     404.3       53    SwPowerCap   |============================    |
     258.744     1740     404.3       53    SwPowerCap   |============================    |
     308.844     1732     486.9       55    SwPowerCap   |============================    |
Average Runtime: 16.4919 us
Average Throughput: 1041.72 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 356.479 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 357 J (avg 1004.1 W over window)
SM Clock: avg 1775.3 MHz sd 120.7 MHz min 1680 MHz max 1965 MHz
Power: avg 308.6 W min 210.514 W max 445.618 W
Temp: avg 32.0 C min 28 C max 38 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.157     1965     210.5       28          none   |================================|
      51.235     1965     210.5       28          none   |================================|
     102.082     1680     283.7       29          none   |===========================     |
     152.979     1680     283.7       29          none   |===========================     |
     203.934     1710     363.2       36    SwPowerCap   |============================    |
     254.787     1710     363.2       36    SwPowerCap   |============================    |
     305.677     1717     445.6       38    SwPowerCap   |============================    |
Average Runtime: 17.0029 us
Average Throughput: 1010.41 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 357.569 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 363 J (avg 1015.5 W over window)
SM Clock: avg 1842.7 MHz sd 107.7 MHz min 1725 MHz max 1965 MHz
Power: avg 289.3 W min 210.609 W max 386.514 W
Temp: avg 36.6 C min 30 C max 41 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.418     1965     210.6       30          none   |================================|
      53.850     1965     215.7       33          none   |================================|
     104.726     1965     215.7       33          none   |================================|
     155.147     1777     305.0       39    SwPowerCap   |=============================   |
     205.395     1777     305.0       39    SwPowerCap   |=============================   |
     255.887     1725     386.5       41    SwPowerCap   |============================    |
     306.372     1725     386.5       41    SwPowerCap   |============================    |
Average Runtime: 16.6792 us
Average Throughput: 1030.02 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 355.451 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 331 J (avg 933.3 W over window)
SM Clock: avg 1838.4 MHz sd 110.0 MHz min 1732 MHz max 1965 MHz
Power: avg 282.2 W min 175.495 W max 386.916 W
Temp: avg 38.9 C min 34 C max 43 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.191     1965     175.5       34          none   |================================|
      51.197     1965     210.5       34          none   |================================|
     102.070     1965     210.5       34          none   |================================|
     153.166     1732     302.5       42    SwPowerCap   |============================    |
     203.917     1732     302.5       42    SwPowerCap   |============================    |
     254.041     1755     386.9       43    SwPowerCap   |=============================   |
     304.904     1755     386.9       43    SwPowerCap   |=============================   |
Average Runtime: 16.4032 us
Average Throughput: 1047.35 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 356.492 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 311 J (avg 873.3 W over window)
SM Clock: avg 1808.4 MHz sd 135.8 MHz min 1680 MHz max 1965 MHz
Power: avg 300.6 W min 206.767 W max 401.559 W
Temp: avg 43.7 C min 38 C max 48 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.161     1965     206.8       38          none   |================================|
      52.025     1965     228.5       39          none   |================================|
     102.762     1965     228.5       39          none   |================================|
     153.462     1680     318.5       47    SwPowerCap   |===========================     |
     204.191     1680     318.5       47    SwPowerCap   |===========================     |
     254.972     1702     401.6       48    SwPowerCap   |============================    |
     305.715     1702     401.6       48    SwPowerCap   |============================    |
Average Runtime: 16.8445 us
Average Throughput: 1019.91 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 358.115 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 300 J (avg 839.9 W over window)
SM Clock: avg 1795.6 MHz sd 147.0 MHz min 1657 MHz max 1965 MHz
Power: avg 314.2 W min 214.526 W max 416.122 W
Temp: avg 43.7 C min 36 C max 47 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.134     1965     214.5       36          none   |================================|
      53.117     1965     242.9       43          none   |================================|
     104.163     1965     242.9       43          none   |================================|
     154.928     1657     333.3       45    SwPowerCap   |===========================     |
     205.846     1657     333.3       45    SwPowerCap   |===========================     |
     256.620     1680     416.1       47    SwPowerCap   |===========================     |
     307.499     1680     416.1       47    SwPowerCap   |===========================     |
Average Runtime: 16.9307 us
Average Throughput: 1014.72 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 356.435 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 364 J (avg 1021.7 W over window)
SM Clock: avg 1831.9 MHz sd 104.0 MHz min 1717 MHz max 1965 MHz
Power: avg 317.7 W min 227.046 W max 452.507 W
Temp: avg 39.6 C min 34 C max 45 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.117     1965     227.0       34          none   |================================|
      51.600     1965     227.0       34          none   |================================|
     103.462     1867     287.9       39    SwPowerCap   |==============================  |
     154.017     1867     287.9       39    SwPowerCap   |==============================  |
     204.810     1717     370.6       43    SwPowerCap   |============================    |
     255.539     1717     370.6       43    SwPowerCap   |============================    |
     306.166     1725     452.5       45    SwPowerCap   |============================    |
Average Runtime: 16.7396 us
Average Throughput: 1026.3 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 363.142 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 309 J (avg 851.3 W over window)
SM Clock: avg 1800.7 MHz sd 105.6 MHz min 1717 MHz max 1965 MHz
Power: avg 333.0 W min 231.897 W max 471.623 W
Temp: avg 42.4 C min 36 C max 47 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.309     1965     231.9       36          none   |================================|
      58.879     1965     231.9       36          none   |================================|
     110.055     1762     308.5       44    SwPowerCap   |=============================   |
     160.642     1762     308.5       44    SwPowerCap   |=============================   |
     211.574     1717     389.4       45    SwPowerCap   |============================    |
     261.949     1717     389.4       45    SwPowerCap   |============================    |
     312.394     1717     471.6       47    SwPowerCap   |============================    |
Average Runtime: 16.7485 us
Average Throughput: 1025.75 TFLOP/s
```

</details>

### 4096x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2137.477 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2128 J (avg 995.8 W over window)
SM Clock: avg 1521.6 MHz sd 123.5 MHz min 1470 MHz max 1965 MHz
Power: avg 794.1 W min 208.537 W max 997.522 W
Temp: avg 47.4 C min 33 C max 51 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.140     1965     208.5       33          none   |================================|
      52.688     1965     208.5       33          none   |================================|
     103.534     1965     263.5       33          none   |================================|
     154.383     1507     263.5       33          none   |=========================       |
     205.242     1507     335.4       42    SwPowerCap   |=========================       |
     256.132     1522     435.8       42    SwPowerCap   |=========================       |
     307.001     1522     435.8       44    SwPowerCap   |=========================       |
     357.867     1492     518.4       45    SwPowerCap   |========================        |
     408.756     1492     518.4       45    SwPowerCap   |========================        |
     459.634     1507     598.8       47    SwPowerCap   |=========================       |
     510.514     1507     598.8       47    SwPowerCap   |=========================       |
     561.423     1485     676.5       47    SwPowerCap   |========================        |
     612.247     1485     676.5       47    SwPowerCap   |========================        |
     663.006     1470     751.8       48    SwPowerCap   |========================        |
     713.798     1470     751.8       48    SwPowerCap   |========================        |
     764.653     1477     824.1       48    SwPowerCap   |========================        |
     815.443     1477     824.1       48    SwPowerCap   |========================        |
     866.313     1477     897.1       49    SwPowerCap   |========================        |
     917.164     1477     897.1       49    SwPowerCap   |========================        |
     968.037     1492     971.2       49    SwPowerCap   |========================        |
    1018.848     1492     971.2       49    SwPowerCap   |========================        |
    1069.746     1485     997.5       50    SwPowerCap   |========================        |
    1120.498     1485     997.5       50    SwPowerCap   |========================        |
    1171.440     1485     992.3       50    SwPowerCap   |========================        |
    1222.164     1485     992.3       50    SwPowerCap   |========================        |
    1273.177     1485     988.4       50    SwPowerCap   |========================        |
    1323.899     1485     988.4       50    SwPowerCap   |========================        |
    1374.911     1477     984.3       50    SwPowerCap   |========================        |
    1425.594     1477     984.3       50    SwPowerCap   |========================        |
    1476.580     1485     981.3       51    SwPowerCap   |========================        |
    1527.313     1485     981.3       51    SwPowerCap   |========================        |
    1578.361     1485     981.8       51    SwPowerCap   |========================        |
    1629.116     1485     981.8       51    SwPowerCap   |========================        |
    1679.885     1485     984.6       51    SwPowerCap   |========================        |
    1730.667     1485     984.6       51    SwPowerCap   |========================        |
    1781.568     1485     986.2       51    SwPowerCap   |========================        |
    1832.320     1485     986.2       51    SwPowerCap   |========================        |
    1883.336     1485     987.3       51    SwPowerCap   |========================        |
    1934.079     1485     987.3       51    SwPowerCap   |========================        |
    1985.005     1477     986.3       51    SwPowerCap   |========================        |
    2035.791     1477     986.3       51    SwPowerCap   |========================        |
    2086.676     1485     985.8       51    SwPowerCap   |========================        |
Average Runtime: 106.747 us
Average Throughput: 1287.52 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2135.139 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2131 J (avg 998.2 W over window)
SM Clock: avg 1497.6 MHz sd 130.7 MHz min 1417 MHz max 1965 MHz
Power: avg 792.2 W min 214.792 W max 1012 W
Temp: avg 45.8 C min 32 C max 49 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.161     1965     214.8       32          none   |================================|
      51.597     1965     220.8       32          none   |================================|
     102.413     1965     220.8       32          none   |================================|
     153.252     1432     314.8       43    SwPowerCap   |=======================         |
     203.973     1432     314.8       43    SwPowerCap   |=======================         |
     254.711     1477     396.7       42    SwPowerCap   |========================        |
     305.407     1477     396.7       42    SwPowerCap   |========================        |
     357.097     1507     480.7       44    SwPowerCap   |=========================       |
     407.740     1500     480.7       44    SwPowerCap   |========================        |
     458.445     1500     563.5       45    SwPowerCap   |========================        |
     509.176     1417     563.5       45    SwPowerCap   |=======================         |
     559.958     1417     648.7       46    SwPowerCap   |=======================         |
     610.912     1455     720.4       46    SwPowerCap   |========================        |
     661.765     1455     720.4       46    SwPowerCap   |========================        |
     712.560     1462     794.6       47    SwPowerCap   |========================        |
     763.381     1462     794.6       47    SwPowerCap   |========================        |
     814.180     1462     867.2       47    SwPowerCap   |========================        |
     865.006     1462     867.2       47    SwPowerCap   |========================        |
     915.797     1462     939.5       47    SwPowerCap   |========================        |
     966.613     1462     939.5       47    SwPowerCap   |========================        |
    1017.415     1462    1012.0       47    SwPowerCap   |========================        |
    1068.248     1462    1012.0       47    SwPowerCap   |========================        |
    1119.040     1462     995.3       48    SwPowerCap   |========================        |
    1169.850     1462     995.3       48    SwPowerCap   |========================        |
    1220.563     1462     995.5       48    SwPowerCap   |========================        |
    1271.405     1462     995.5       48    SwPowerCap   |========================        |
    1322.070     1462     990.7       48    SwPowerCap   |========================        |
    1372.845     1462     990.7       48    SwPowerCap   |========================        |
    1423.584     1462     986.4       48    SwPowerCap   |========================        |
    1474.381     1462     986.4       48    SwPowerCap   |========================        |
    1525.095     1462     986.2       48    SwPowerCap   |========================        |
    1575.960     1462     986.2       48    SwPowerCap   |========================        |
    1626.737     1462     987.5       48    SwPowerCap   |========================        |
    1677.656     1462     987.5       48    SwPowerCap   |========================        |
    1728.382     1462     987.9       48    SwPowerCap   |========================        |
    1779.283     1462     987.9       48    SwPowerCap   |========================        |
    1829.953     1462     988.2       48    SwPowerCap   |========================        |
    1880.872     1462     988.2       48    SwPowerCap   |========================        |
    1931.596     1462     988.4       49    SwPowerCap   |========================        |
    1982.550     1462     988.4       49    SwPowerCap   |========================        |
    2033.301     1462     988.1       49    SwPowerCap   |========================        |
    2084.333     1462     988.1       49    SwPowerCap   |========================        |
Average Runtime: 107.227 us
Average Throughput: 1281.75 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2186.520 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2145 J (avg 981.3 W over window)
SM Clock: avg 1507.8 MHz sd 127.7 MHz min 1440 MHz max 1965 MHz
Power: avg 790.7 W min 211.136 W max 1006.24 W
Temp: avg 52.8 C min 38 C max 55 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.189     1965     211.1       38          none   |================================|
      51.765     1965     247.1       47          none   |================================|
     102.549     1965     247.1       47          none   |================================|
     153.347     1492     335.0       48    SwPowerCap   |========================        |
     204.086     1492     335.0       48    SwPowerCap   |========================        |
     254.855     1485     417.7       50    SwPowerCap   |========================        |
     305.545     1485     417.7       50    SwPowerCap   |========================        |
     356.344     1515     499.4       51    SwPowerCap   |=========================       |
     407.080     1515     499.4       51    SwPowerCap   |=========================       |
     457.894     1492     584.1       52    SwPowerCap   |========================        |
     508.849     1492     584.1       52    SwPowerCap   |========================        |
     559.661     1440     658.7       52    SwPowerCap   |=======================         |
     610.496     1440     658.7       52    SwPowerCap   |=======================         |
     661.343     1485     732.7       53    SwPowerCap   |========================        |
     712.152     1485     732.7       53    SwPowerCap   |========================        |
     763.002     1462     811.8       53    SwPowerCap   |========================        |
     822.890     1462     811.8       53    SwPowerCap   |========================        |
     873.519     1470     884.6       54    SwPowerCap   |========================        |
     924.268     1470     884.6       54    SwPowerCap   |========================        |
     974.963     1470     957.3       54    SwPowerCap   |========================        |
    1025.709     1470     957.3       54    SwPowerCap   |========================        |
    1076.456     1470    1006.2       54    SwPowerCap   |========================        |
    1127.196     1470    1006.2       54    SwPowerCap   |========================        |
    1177.954     1470     992.2       55    SwPowerCap   |========================        |
    1228.637     1470     992.2       55    SwPowerCap   |========================        |
    1279.392     1470     990.2       55    SwPowerCap   |========================        |
    1330.003     1470     990.2       55    SwPowerCap   |========================        |
    1380.806     1470     983.7       55    SwPowerCap   |========================        |
    1431.431     1470     983.7       55    SwPowerCap   |========================        |
    1482.317     1470     980.9       55    SwPowerCap   |========================        |
    1532.969     1470     980.9       55    SwPowerCap   |========================        |
    1584.114     1470     981.8       55    SwPowerCap   |========================        |
    1634.709     1470     981.8       55    SwPowerCap   |========================        |
    1693.772     1455     986.2       55    SwPowerCap   |========================        |
    1747.624     1470     985.8       55    SwPowerCap   |========================        |
    1798.435     1470     985.8       55    SwPowerCap   |========================        |
    1850.198     1470     985.4       55    SwPowerCap   |========================        |
    1901.102     1470     985.4       55    SwPowerCap   |========================        |
    1952.008     1455     985.4       55    SwPowerCap   |========================        |
    2009.887     1455     985.4       55    SwPowerCap   |========================        |
    2061.721     1462     985.3       55    SwPowerCap   |========================        |
    2135.866     1462     985.3       55    SwPowerCap   |========================        |
Average Runtime: 107.31 us
Average Throughput: 1280.77 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2137.008 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2106 J (avg 985.8 W over window)
SM Clock: avg 1503.2 MHz sd 108.5 MHz min 1425 MHz max 1965 MHz
Power: avg 791.5 W min 220.385 W max 991.895 W
Temp: avg 39.5 C min 24 C max 43 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.155     1965     220.4       24          none   |================================|
      53.732     1965     220.4       24          none   |================================|
     104.711     1560     293.7       33          none   |=========================       |
     155.549     1560     293.7       33          none   |=========================       |
     206.600     1425     373.4       34    SwPowerCap   |=======================         |
     257.429     1425     373.4       34    SwPowerCap   |=======================         |
     307.562     1537     448.4       35    SwPowerCap   |=========================       |
     358.377     1537     448.4       35    SwPowerCap   |=========================       |
     408.431     1507     531.5       38    SwPowerCap   |=========================       |
     487.718     1432     608.8       39    SwPowerCap   |=======================         |
     538.762     1432     608.8       39    SwPowerCap   |=======================         |
     590.598     1455     680.8       39    SwPowerCap   |========================        |
     641.647     1455     680.8       39    SwPowerCap   |========================        |
     712.988     1470     755.4       40    SwPowerCap   |========================        |
     763.801     1470     755.4       40    SwPowerCap   |========================        |
     814.741     1470     828.8       40    SwPowerCap   |========================        |
     865.546     1470     828.8       40    SwPowerCap   |========================        |
     916.569     1485     902.5       41    SwPowerCap   |========================        |
     967.379     1485     902.5       41    SwPowerCap   |========================        |
    1017.462     1485     976.4       41    SwPowerCap   |========================        |
    1068.276     1485     976.4       41    SwPowerCap   |========================        |
    1118.328     1470     989.4       42    SwPowerCap   |========================        |
    1169.139     1470     989.4       42    SwPowerCap   |========================        |
    1219.202     1485     988.2       42    SwPowerCap   |========================        |
    1269.944     1485     988.2       42    SwPowerCap   |========================        |
    1320.012     1485     991.9       42    SwPowerCap   |========================        |
    1370.710     1485     991.9       42    SwPowerCap   |========================        |
    1421.708     1485     987.4       42    SwPowerCap   |========================        |
    1472.401     1485     987.4       42    SwPowerCap   |========================        |
    1523.312     1485     984.2       42    SwPowerCap   |========================        |
    1574.013     1485     984.2       42    SwPowerCap   |========================        |
    1624.907     1462     986.8       42    SwPowerCap   |========================        |
    1675.580     1470     986.8       42    SwPowerCap   |========================        |
    1726.467     1470     985.9       43    SwPowerCap   |========================        |
    1777.162     1470     985.9       43    SwPowerCap   |========================        |
    1829.112     1470     985.5       43    SwPowerCap   |========================        |
    1880.923     1485     985.8       43    SwPowerCap   |========================        |
    1931.966     1485     985.8       43    SwPowerCap   |========================        |
    1984.788     1485     986.1       43    SwPowerCap   |========================        |
    2035.894     1485     986.1       43    SwPowerCap   |========================        |
    2086.667     1455     984.6       43    SwPowerCap   |========================        |
Average Runtime: 107.27 us
Average Throughput: 1281.24 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2098.268 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2047 J (avg 975.7 W over window)
SM Clock: avg 1530.9 MHz sd 99.3 MHz min 1492 MHz max 1965 MHz
Power: avg 779.2 W min 173.575 W max 1000.79 W
Temp: avg 49.8 C min 34 C max 54 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.240     1965     173.6       34          none   |================================|
      55.111     1965     173.6       34          none   |================================|
     106.083     1530     262.3       43    SwPowerCap   |=========================       |
     157.032     1530     262.3       43    SwPowerCap   |=========================       |
     208.081     1537     354.4       43    SwPowerCap   |=========================       |
     259.085     1537     354.4       43    SwPowerCap   |=========================       |
     310.108     1545     440.1       47    SwPowerCap   |=========================       |
     361.162     1545     440.1       47    SwPowerCap   |=========================       |
     412.151     1522     527.8       48    SwPowerCap   |=========================       |
     462.273     1522     527.8       48    SwPowerCap   |=========================       |
     513.207     1522     611.5       48    SwPowerCap   |=========================       |
     564.222     1522     611.5       48    SwPowerCap   |=========================       |
     615.204     1492     690.5       50    SwPowerCap   |========================        |
     666.258     1492     690.5       50    SwPowerCap   |========================        |
     717.329     1500     766.9       50    SwPowerCap   |========================        |
     768.334     1500     766.9       50    SwPowerCap   |========================        |
     819.386     1500     845.0       51    SwPowerCap   |========================        |
     870.323     1500     845.0       51    SwPowerCap   |========================        |
     921.417     1507     922.8       52    SwPowerCap   |=========================       |
     972.338     1507     922.8       52    SwPowerCap   |=========================       |
    1023.339     1515    1000.8       52    SwPowerCap   |=========================       |
    1075.256     1515    1000.8       52    SwPowerCap   |=========================       |
    1126.243     1500     995.0       52    SwPowerCap   |========================        |
    1177.303     1500     995.0       52    SwPowerCap   |========================        |
    1228.271     1500     992.0       52    SwPowerCap   |========================        |
    1279.346     1500     992.0       52    SwPowerCap   |========================        |
    1330.318     1500     988.0       53    SwPowerCap   |========================        |
    1381.357     1500     988.0       53    SwPowerCap   |========================        |
    1437.258     1500     985.2       53    SwPowerCap   |========================        |
    1488.333     1500     985.2       53    SwPowerCap   |========================        |
    1539.257     1507     982.0       53    SwPowerCap   |=========================       |
    1590.285     1507     982.0       53    SwPowerCap   |=========================       |
    1641.185     1500     983.7       53    SwPowerCap   |========================        |
    1691.231     1500     983.7       53    SwPowerCap   |========================        |
    1742.254     1492     986.3       53    SwPowerCap   |========================        |
    1793.236     1492     986.3       53    SwPowerCap   |========================        |
    1844.095     1500     987.3       53    SwPowerCap   |========================        |
    1895.185     1500     987.3       53    SwPowerCap   |========================        |
    1946.014     1500     986.2       53    SwPowerCap   |========================        |
    1997.024     1500     986.2       53    SwPowerCap   |========================        |
    2047.986     1500     985.7       54    SwPowerCap   |========================        |
Average Runtime: 104.997 us
Average Throughput: 1308.98 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2194.025 ms (43 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2162 J (avg 985.9 W over window)
SM Clock: avg 1489.8 MHz sd 135.7 MHz min 1410 MHz max 1965 MHz
Power: avg 789.7 W min 206.416 W max 1014.33 W
Temp: avg 41.9 C min 28 C max 45 C
Throttle: SwPowerCap

Trace (43 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.119     1965     206.4       28          none   |================================|
      51.696     1965     222.5       33          none   |================================|
     102.522     1965     222.5       33          none   |================================|
     153.295     1567     321.0       38    SwPowerCap   |==========================      |
     204.247     1567     321.0       38    SwPowerCap   |==========================      |
     255.016     1567     411.8       39    SwPowerCap   |==========================      |
     305.933     1567     411.8       39    SwPowerCap   |==========================      |
     356.666     1447     492.1       39    SwPowerCap   |========================        |
     407.605     1447     492.1       39    SwPowerCap   |========================        |
     458.371     1477     575.5       42    SwPowerCap   |========================        |
     509.386     1477     575.5       42    SwPowerCap   |========================        |
     560.150     1410     649.9       41    SwPowerCap   |=======================         |
     611.104     1410     649.9       41    SwPowerCap   |=======================         |
     661.885     1425     728.1       42    SwPowerCap   |=======================         |
     712.966     1425     728.1       42    SwPowerCap   |=======================         |
     763.735     1425     803.5       42    SwPowerCap   |=======================         |
     814.759     1425     803.5       42    SwPowerCap   |=======================         |
     865.536     1447     876.4       43    SwPowerCap   |========================        |
     916.508     1447     876.4       43    SwPowerCap   |========================        |
     967.268     1447     936.4       43    SwPowerCap   |========================        |
    1018.115     1447     936.4       43    SwPowerCap   |========================        |
    1069.066     1425    1014.3       43    SwPowerCap   |=======================         |
    1119.926     1425    1014.3       43    SwPowerCap   |=======================         |
    1170.677     1440     998.7       43    SwPowerCap   |=======================         |
    1221.569     1440     998.7       43    SwPowerCap   |=======================         |
    1272.338     1440     983.0       44    SwPowerCap   |=======================         |
    1323.264     1447     983.0       44    SwPowerCap   |========================        |
    1374.044     1447     981.9       44    SwPowerCap   |========================        |
    1424.868     1447     981.9       44    SwPowerCap   |========================        |
    1480.889     1447     978.7       44    SwPowerCap   |========================        |
    1532.797     1447     981.9       44    SwPowerCap   |========================        |
    1583.647     1447     981.9       44    SwPowerCap   |========================        |
    1634.427     1440     983.1       44    SwPowerCap   |=======================         |
    1685.318     1440     983.1       44    SwPowerCap   |=======================         |
    1736.146     1440     983.7       44    SwPowerCap   |=======================         |
    1787.117     1440     983.7       44    SwPowerCap   |=======================         |
    1837.882     1447     983.7       45    SwPowerCap   |========================        |
    1888.842     1447     983.7       45    SwPowerCap   |========================        |
    1939.610     1447     983.0       45    SwPowerCap   |========================        |
    1990.432     1447     983.0       45    SwPowerCap   |========================        |
    2041.235     1447     983.4       45    SwPowerCap   |========================        |
    2092.279     1447     983.4       45    SwPowerCap   |========================        |
    2143.034     1447     984.6       45    SwPowerCap   |========================        |
Average Runtime: 108.81 us
Average Throughput: 1263.11 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2190.041 ms (43 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2132 J (avg 973.6 W over window)
SM Clock: avg 1500.3 MHz sd 128.0 MHz min 1425 MHz max 1965 MHz
Power: avg 801.7 W min 224.841 W max 1008.1 W
Temp: avg 55.3 C min 42 C max 58 C
Throttle: SwPowerCap

Trace (43 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.257     1965     224.8       42          none   |================================|
      51.898     1965     269.6       42          none   |================================|
     102.645     1965     269.6       42          none   |================================|
     153.818     1477     354.0       51    SwPowerCap   |========================        |
     204.604     1477     354.0       51    SwPowerCap   |========================        |
     255.713     1492     420.9       52    SwPowerCap   |========================        |
     306.482     1492     420.9       52    SwPowerCap   |========================        |
     357.577     1492     518.5       54    SwPowerCap   |========================        |
     408.370     1492     518.5       54    SwPowerCap   |========================        |
     458.479     1492     591.3       55    SwPowerCap   |========================        |
     509.327     1492     591.3       55    SwPowerCap   |========================        |
     559.618     1425     675.7       56    SwPowerCap   |=======================         |
     610.454     1425     675.7       56    SwPowerCap   |=======================         |
     661.458     1455     748.2       56    SwPowerCap   |========================        |
     712.272     1455     748.2       56    SwPowerCap   |========================        |
     764.214     1462     808.7       56    SwPowerCap   |========================        |
     814.960     1462     808.7       56    SwPowerCap   |========================        |
     866.010     1462     892.8       56    SwPowerCap   |========================        |
     916.763     1462     892.8       56    SwPowerCap   |========================        |
     967.694     1462     951.1       57    SwPowerCap   |========================        |
    1018.475     1462     951.1       57    SwPowerCap   |========================        |
    1069.468     1470    1008.1       57    SwPowerCap   |========================        |
    1119.664     1470    1008.1       57    SwPowerCap   |========================        |
    1169.805     1462     996.9       57    SwPowerCap   |========================        |
    1223.683     1462     996.9       57    SwPowerCap   |========================        |
    1274.797     1462     994.9       57    SwPowerCap   |========================        |
    1325.595     1462     994.9       57    SwPowerCap   |========================        |
    1376.638     1462     992.1       57    SwPowerCap   |========================        |
    1427.365     1462     992.1       57    SwPowerCap   |========================        |
    1478.384     1462     985.9       57    SwPowerCap   |========================        |
    1529.133     1462     985.9       57    SwPowerCap   |========================        |
    1580.024     1462     984.4       57    SwPowerCap   |========================        |
    1630.906     1462     984.4       57    SwPowerCap   |========================        |
    1681.825     1462     985.4       58    SwPowerCap   |========================        |
    1732.620     1462     985.4       58    SwPowerCap   |========================        |
    1783.656     1462     986.7       58    SwPowerCap   |========================        |
    1833.772     1462     986.7       58    SwPowerCap   |========================        |
    1884.676     1462     986.8       58    SwPowerCap   |========================        |
    1935.529     1462     986.8       58    SwPowerCap   |========================        |
    1986.458     1462     987.0       58    SwPowerCap   |========================        |
    2037.225     1462     987.0       58    SwPowerCap   |========================        |
    2088.269     1462     986.1       58    SwPowerCap   |========================        |
    2139.046     1462     986.1       58    SwPowerCap   |========================        |
Average Runtime: 108.593 us
Average Throughput: 1265.64 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2138.579 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2131 J (avg 996.6 W over window)
SM Clock: avg 1517.7 MHz sd 105.0 MHz min 1470 MHz max 1965 MHz
Power: avg 787.9 W min 201.147 W max 1008.52 W
Temp: avg 46.0 C min 32 C max 49 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.172     1965     201.1       32          none   |================================|
      51.535     1965     201.1       32          none   |================================|
     102.411     1672     247.6       32          none   |===========================     |
     152.999     1515     247.6       32          none   |=========================       |
     203.821     1515     329.0       42    SwPowerCap   |=========================       |
     254.479     1515     329.0       42    SwPowerCap   |=========================       |
     305.307     1515     417.8       44    SwPowerCap   |=========================       |
     355.952     1522     502.7       44    SwPowerCap   |=========================       |
     406.802     1522     502.7       45    SwPowerCap   |=========================       |
     457.436     1522     589.8       46    SwPowerCap   |=========================       |
     508.235     1522     589.8       46    SwPowerCap   |=========================       |
     558.879     1470     661.8       47    SwPowerCap   |========================        |
     609.637     1470     661.8       47    SwPowerCap   |========================        |
     661.427     1470     729.9       47    SwPowerCap   |========================        |
     712.186     1470     729.9       47    SwPowerCap   |========================        |
     763.170     1477     817.0       47    SwPowerCap   |========================        |
     813.850     1477     817.0       47    SwPowerCap   |========================        |
     864.683     1470     890.5       48    SwPowerCap   |========================        |
     915.441     1470     890.5       48    SwPowerCap   |========================        |
     966.347     1492     964.9       48    SwPowerCap   |========================        |
    1017.045     1492     964.9       48    SwPowerCap   |========================        |
    1068.029     1492    1008.5       48    SwPowerCap   |========================        |
    1118.711     1492    1008.5       48    SwPowerCap   |========================        |
    1169.671     1492     995.6       48    SwPowerCap   |========================        |
    1220.348     1492     995.6       48    SwPowerCap   |========================        |
    1271.307     1492     992.5       48    SwPowerCap   |========================        |
    1322.009     1492     992.5       48    SwPowerCap   |========================        |
    1372.958     1470     988.8       48    SwPowerCap   |========================        |
    1424.704     1470     988.8       48    SwPowerCap   |========================        |
    1477.720     1492     984.8       48    SwPowerCap   |========================        |
    1528.462     1492     984.8       48    SwPowerCap   |========================        |
    1579.341     1492     987.2       49    SwPowerCap   |========================        |
    1630.074     1492     987.2       49    SwPowerCap   |========================        |
    1681.023     1492     988.6       49    SwPowerCap   |========================        |
    1731.904     1492     988.6       49    SwPowerCap   |========================        |
    1782.873     1492     988.0       49    SwPowerCap   |========================        |
    1833.603     1492     988.0       49    SwPowerCap   |========================        |
    1884.480     1470     988.2       49    SwPowerCap   |========================        |
    1935.212     1470     988.2       49    SwPowerCap   |========================        |
    1986.116     1492     987.6       49    SwPowerCap   |========================        |
    2036.841     1492     987.6       49    SwPowerCap   |========================        |
    2087.827     1485     987.4       49    SwPowerCap   |========================        |
Average Runtime: 106.427 us
Average Throughput: 1291.4 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2137.656 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2086 J (avg 976.0 W over window)
SM Clock: avg 1510.7 MHz sd 148.6 MHz min 1425 MHz max 1965 MHz
Power: avg 796.3 W min 242.089 W max 1004.13 W
Temp: avg 49.9 C min 36 C max 53 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.287     1965     242.1       36          none   |================================|
      54.178     1965     242.1       36          none   |================================|
     104.874     1965     303.5       41          none   |================================|
     155.557     1965     303.5       41          none   |================================|
     206.343     1500     370.6       46    SwPowerCap   |========================        |
     257.115     1500     370.6       46    SwPowerCap   |========================        |
     308.010     1500     461.4       48    SwPowerCap   |========================        |
     358.729     1500     461.4       48    SwPowerCap   |========================        |
     409.510     1500     539.3       49    SwPowerCap   |========================        |
     460.318     1500     539.3       49    SwPowerCap   |========================        |
     511.109     1500     618.3       50    SwPowerCap   |========================        |
     561.941     1425     618.3       50    SwPowerCap   |=======================         |
     612.765     1425     690.3       50    SwPowerCap   |=======================         |
     663.609     1447     690.3       50    SwPowerCap   |========================        |
     713.829     1447     761.5       50    SwPowerCap   |========================        |
     764.031     1455     761.5       50    SwPowerCap   |========================        |
     814.927     1455     835.4       51    SwPowerCap   |========================        |
     865.697     1462     910.3       51    SwPowerCap   |========================        |
     916.690     1462     910.3       51    SwPowerCap   |========================        |
     967.571     1462     985.1       51    SwPowerCap   |========================        |
    1018.532     1462     985.1       51    SwPowerCap   |========================        |
    1069.473     1470    1004.1       52    SwPowerCap   |========================        |
    1120.055     1470    1004.1       52    SwPowerCap   |========================        |
    1171.004     1455     999.5       52    SwPowerCap   |========================        |
    1221.294     1455     999.5       52    SwPowerCap   |========================        |
    1272.281     1462     995.6       52    SwPowerCap   |========================        |
    1322.842     1462     995.6       52    SwPowerCap   |========================        |
    1374.727     1447     989.4       52    SwPowerCap   |========================        |
    1425.562     1447     989.4       52    SwPowerCap   |========================        |
    1476.424     1447     987.1       52    SwPowerCap   |========================        |
    1527.244     1447     987.1       52    SwPowerCap   |========================        |
    1578.075     1462     988.1       52    SwPowerCap   |========================        |
    1628.891     1462     988.1       52    SwPowerCap   |========================        |
    1679.919     1455     991.1       52    SwPowerCap   |========================        |
    1730.836     1455     991.1       52    SwPowerCap   |========================        |
    1781.848     1455     990.8       53    SwPowerCap   |========================        |
    1832.815     1455     990.8       53    SwPowerCap   |========================        |
    1883.121     1462     990.9       53    SwPowerCap   |========================        |
    1933.812     1462     990.9       53    SwPowerCap   |========================        |
    1984.795     1455     990.9       53    SwPowerCap   |========================        |
    2035.799     1455     990.9       53    SwPowerCap   |========================        |
    2086.569     1447     989.7       53    SwPowerCap   |========================        |
Average Runtime: 107.21 us
Average Throughput: 1281.96 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2150.461 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2139 J (avg 994.9 W over window)
SM Clock: avg 1506.8 MHz sd 112.9 MHz min 1462 MHz max 1965 MHz
Power: avg 788.0 W min 219.954 W max 1000.31 W
Temp: avg 52.3 C min 39 C max 55 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.177     1965     220.0       39          none   |================================|
      51.471     1965     220.0       39          none   |================================|
     102.496     1687     282.6       39          none   |===========================     |
     153.381     1687     282.6       39          none   |===========================     |
     204.258     1485     349.6       48          none   |========================        |
     255.173     1485     349.6       48          none   |========================        |
     306.175     1507     445.5       50    SwPowerCap   |=========================       |
     357.172     1507     445.5       50    SwPowerCap   |=========================       |
     408.085     1492     528.1       52    SwPowerCap   |========================        |
     459.312     1492     528.1       52    SwPowerCap   |========================        |
     510.318     1507     611.8       53    SwPowerCap   |=========================       |
     561.184     1507     611.8       53    SwPowerCap   |=========================       |
     612.008     1462     685.1       53    SwPowerCap   |========================        |
     662.822     1462     685.1       53    SwPowerCap   |========================        |
     713.646     1462     760.7       53    SwPowerCap   |========================        |
     764.560     1462     760.7       53    SwPowerCap   |========================        |
     815.329     1462     819.1       54    SwPowerCap   |========================        |
     866.232     1477     904.7       54    SwPowerCap   |========================        |
     916.991     1477     904.7       54    SwPowerCap   |========================        |
     967.720     1477     978.1       54    SwPowerCap   |========================        |
    1018.665     1477     978.1       54    SwPowerCap   |========================        |
    1070.848     1462    1000.3       54    SwPowerCap   |========================        |
    1122.652     1462    1000.3       54    SwPowerCap   |========================        |
    1173.406     1462     993.0       54    SwPowerCap   |========================        |
    1224.246     1462     993.0       54    SwPowerCap   |========================        |
    1285.351     1462     990.5       55    SwPowerCap   |========================        |
    1336.084     1462     990.5       55    SwPowerCap   |========================        |
    1387.009     1462     986.2       55    SwPowerCap   |========================        |
    1437.939     1462     986.2       55    SwPowerCap   |========================        |
    1488.884     1470     982.0       55    SwPowerCap   |========================        |
    1539.853     1470     982.0       55    SwPowerCap   |========================        |
    1590.658     1470     984.6       55    SwPowerCap   |========================        |
    1641.620     1470     984.6       55    SwPowerCap   |========================        |
    1692.565     1470     985.3       55    SwPowerCap   |========================        |
    1743.482     1470     985.3       55    SwPowerCap   |========================        |
    1794.447     1470     985.6       55    SwPowerCap   |========================        |
    1845.378     1470     985.6       55    SwPowerCap   |========================        |
    1896.349     1462     986.7       55    SwPowerCap   |========================        |
    1947.244     1462     986.7       55    SwPowerCap   |========================        |
    1998.161     1470     986.1       55    SwPowerCap   |========================        |
    2049.095     1470     986.1       55    SwPowerCap   |========================        |
    2099.280     1462     985.5       55    SwPowerCap   |========================        |
Average Runtime: 107.233 us
Average Throughput: 1281.69 TFLOP/s
```

</details>

### 8192x8192x8192

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4101.646 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4026 J (avg 981.7 W over window)
SM Clock: avg 1257.4 MHz sd 120.6 MHz min 1170 MHz max 1965 MHz
Power: avg 897.4 W min 249.069 W max 1019.66 W
Temp: avg 53.2 C min 37 C max 56 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.310     1965     249.1       37          none   |================================|
      95.326     1965     249.1       37          none   |================================|
     146.281     1237     345.6       47          none   |====================            |
     197.403     1237     345.6       47          none   |====================            |
     248.398     1245     430.8       48    SwPowerCap   |====================            |
     299.535     1245     430.8       48    SwPowerCap   |====================            |
     350.517     1290     508.6       50    SwPowerCap   |=====================           |
     401.623     1290     508.6       50    SwPowerCap   |=====================           |
     451.767     1342     585.5       51    SwPowerCap   |======================          |
     502.043     1342     585.5       51    SwPowerCap   |======================          |
     552.194     1305     663.3       52    SwPowerCap   |=====================           |
     602.272     1305     663.3       52    SwPowerCap   |=====================           |
     652.547     1192     737.1       52    SwPowerCap   |===================             |
     703.702     1192     737.1       52    SwPowerCap   |===================             |
     753.847     1170     809.5       52    SwPowerCap   |===================             |
     803.988     1170     809.5       52    SwPowerCap   |===================             |
     854.077     1200     884.3       52    SwPowerCap   |====================            |
     904.394     1200     884.3       52    SwPowerCap   |====================            |
     955.553     1207     957.2       53    SwPowerCap   |====================            |
    1006.010     1207     957.2       53    SwPowerCap   |====================            |
    1057.115     1230    1019.7       53    SwPowerCap   |====================            |
    1108.199     1230    1019.7       53    SwPowerCap   |====================            |
    1158.399     1230    1003.6       53    SwPowerCap   |====================            |
    1209.538     1230    1003.6       53    SwPowerCap   |====================            |
    1260.545     1222     999.6       53    SwPowerCap   |====================            |
    1311.719     1222     999.6       53    SwPowerCap   |====================            |
    1362.706     1185     996.8       53    SwPowerCap   |===================             |
    1412.849     1185     996.8       53    SwPowerCap   |===================             |
    1463.886     1192     992.8       54    SwPowerCap   |===================             |
    1514.411     1192     992.8       54    SwPowerCap   |===================             |
    1565.398     1207     988.9       54    SwPowerCap   |====================            |
    1615.803     1230     988.9       54    SwPowerCap   |====================            |
    1666.832     1230     988.9       54    SwPowerCap   |====================            |
    1717.206     1207     988.6       54    SwPowerCap   |====================            |
    1768.227     1207     988.6       54    SwPowerCap   |====================            |
    1818.834     1222     988.4       54    SwPowerCap   |====================            |
    1869.888     1222     988.4       54    SwPowerCap   |====================            |
    1920.509     1192     989.6       54    SwPowerCap   |===================             |
    1971.369     1192     989.6       54    SwPowerCap   |===================             |
    2022.068     1185     991.1       54    SwPowerCap   |===================             |
    2073.026     1185     991.1       54    SwPowerCap   |===================             |
    2123.397     1192     988.9       54    SwPowerCap   |===================             |
    2174.340     1192     988.9       54    SwPowerCap   |===================             |
    2224.548     1207     988.7       54    SwPowerCap   |====================            |
    2275.406     1207     988.7       54    SwPowerCap   |====================            |
    2325.766     1192     988.2       55    SwPowerCap   |===================             |
    2376.647     1192     988.2       55    SwPowerCap   |===================             |
    2427.180     1260     987.3       55    SwPowerCap   |=====================           |
    2478.093     1260     987.3       55    SwPowerCap   |=====================           |
    2528.688     1237     989.0       55    SwPowerCap   |====================            |
    2579.509     1237     989.0       55    SwPowerCap   |====================            |
    2630.037     1222     989.5       55    SwPowerCap   |====================            |
    2680.955     1222     989.5       55    SwPowerCap   |====================            |
    2731.303     1237     990.9       55    SwPowerCap   |====================            |
    2782.285     1237     990.9       55    SwPowerCap   |====================            |
    2832.580     1237     990.3       55    SwPowerCap   |====================            |
    2883.585     1237     990.3       55    SwPowerCap   |====================            |
    2933.973     1222     989.0       55    SwPowerCap   |====================            |
    2984.924     1222     989.0       55    SwPowerCap   |====================            |
    3035.766     1237     990.3       55    SwPowerCap   |====================            |
    3086.643     1237     990.3       55    SwPowerCap   |====================            |
    3137.129     1252     991.3       55    SwPowerCap   |====================            |
    3188.117     1252     991.3       55    SwPowerCap   |====================            |
    3238.468     1275     990.5       55    SwPowerCap   |=====================           |
    3289.402     1275     990.5       55    SwPowerCap   |=====================           |
    3339.716     1282     990.0       55    SwPowerCap   |=====================           |
    3390.659     1282     990.0       55    SwPowerCap   |=====================           |
    3441.132     1290     990.0       55    SwPowerCap   |=====================           |
    3492.126     1290     990.0       55    SwPowerCap   |=====================           |
    3542.778     1297     987.5       55    SwPowerCap   |=====================           |
    3593.807     1297     987.5       55    SwPowerCap   |=====================           |
    3644.401     1275     984.8       55    SwPowerCap   |=====================           |
    3695.509     1275     984.8       55    SwPowerCap   |=====================           |
    3746.033     1320     985.9       56    SwPowerCap   |=====================           |
    3797.193     1320     985.9       56    SwPowerCap   |=====================           |
    3847.678     1297     985.4       56    SwPowerCap   |=====================           |
    3898.869     1297     985.4       56    SwPowerCap   |=====================           |
    3949.250     1275     984.5       55    SwPowerCap   |=====================           |
    4000.065     1275     984.5       55    SwPowerCap   |=====================           |
    4050.670     1275     982.1       56    SwPowerCap   |=====================           |
Average Runtime: 811.283 us
Average Throughput: 1355.28 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4160.297 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4116 J (avg 989.4 W over window)
SM Clock: avg 1229.0 MHz sd 170.8 MHz min 1132 MHz max 1965 MHz
Power: avg 886.4 W min 214.613 W max 1015.89 W
Temp: avg 48.9 C min 33 C max 53 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.751     1965     214.6       33          none   |================================|
      53.699     1965     214.6       33          none   |================================|
     104.634     1965     273.2       33          none   |================================|
     155.079     1965     273.2       33          none   |================================|
     206.065     1237     369.5       43    SwPowerCap   |====================            |
     256.528     1237     369.5       43    SwPowerCap   |====================            |
     307.501     1260     443.9       43    SwPowerCap   |=====================           |
     358.015     1260     443.9       43    SwPowerCap   |=====================           |
     408.955     1312     531.3       45    SwPowerCap   |=====================           |
     459.506     1312     531.3       45    SwPowerCap   |=====================           |
     510.430     1237     617.4       46    SwPowerCap   |====================            |
     560.956     1237     617.4       46    SwPowerCap   |====================            |
     611.926     1132     689.4       46    SwPowerCap   |==================              |
     662.292     1132     689.4       46    SwPowerCap   |==================              |
     713.201     1207     752.5       46    SwPowerCap   |====================            |
     763.423     1207     752.5       46    SwPowerCap   |====================            |
     814.314     1222     838.7       47    SwPowerCap   |====================            |
     864.719     1222     838.7       47    SwPowerCap   |====================            |
     915.534     1237     902.0       47    SwPowerCap   |====================            |
     965.974     1237     902.0       47    SwPowerCap   |====================            |
    1016.711     1170     986.8       48    SwPowerCap   |===================             |
    1067.105     1170     986.8       48    SwPowerCap   |===================             |
    1118.061     1140    1015.9       48    SwPowerCap   |===================             |
    1168.525     1147    1015.9       48    SwPowerCap   |===================             |
    1219.427     1147    1000.3       49    SwPowerCap   |===================             |
    1269.820     1192     999.3       49    SwPowerCap   |===================             |
    1320.760     1192     999.3       49    SwPowerCap   |===================             |
    1371.220     1185     993.5       49    SwPowerCap   |===================             |
    1422.234     1185     993.5       49    SwPowerCap   |===================             |
    1472.400     1170     989.2       49    SwPowerCap   |===================             |
    1523.394     1170     989.2       49    SwPowerCap   |===================             |
    1574.618     1170     990.2       49    SwPowerCap   |===================             |
    1625.742     1170     990.2       49    SwPowerCap   |===================             |
    1676.006     1207     991.4       49    SwPowerCap   |====================            |
    1727.106     1207     991.4       49    SwPowerCap   |====================            |
    1777.365     1207     990.0       49    SwPowerCap   |====================            |
    1828.554     1207     990.0       49    SwPowerCap   |====================            |
    1878.844     1177     990.8       50    SwPowerCap   |===================             |
    1930.066     1177     990.8       50    SwPowerCap   |===================             |
    1981.251     1237     989.3       50    SwPowerCap   |====================            |
    2031.817     1237     989.3       50    SwPowerCap   |====================            |
    2082.890     1170     985.8       50    SwPowerCap   |===================             |
    2133.981     1170     985.8       50    SwPowerCap   |===================             |
    2184.992     1155     987.5       50    SwPowerCap   |===================             |
    2236.078     1155     987.5       50    SwPowerCap   |===================             |
    2287.158     1170     988.2       50    SwPowerCap   |===================             |
    2338.272     1170     988.2       50    SwPowerCap   |===================             |
    2388.411     1140     987.4       51    SwPowerCap   |===================             |
    2438.690     1140     987.4       51    SwPowerCap   |===================             |
    2488.885     1200     987.5       51    SwPowerCap   |====================            |
    2539.183     1200     987.5       51    SwPowerCap   |====================            |
    2590.310     1147     989.4       51    SwPowerCap   |===================             |
    2640.521     1147     989.4       51    SwPowerCap   |===================             |
    2690.669     1237     989.4       51    SwPowerCap   |====================            |
    2741.855     1237     989.4       51    SwPowerCap   |====================            |
    2792.099     1132     991.0       52    SwPowerCap   |==================              |
    2843.239     1132     991.0       52    SwPowerCap   |==================              |
    2894.256     1200     989.9       51    SwPowerCap   |====================            |
    2944.503     1200     989.9       51    SwPowerCap   |====================            |
    2995.410     1200     990.4       52    SwPowerCap   |====================            |
    3046.502     1200     990.4       52    SwPowerCap   |====================            |
    3097.395     1200     991.2       52    SwPowerCap   |====================            |
    3147.598     1200     991.2       52    SwPowerCap   |====================            |
    3198.483     1237     988.1       52    SwPowerCap   |====================            |
    3248.615     1237     988.1       52    SwPowerCap   |====================            |
    3299.452     1155     989.1       52    SwPowerCap   |===================             |
    3349.590     1155     989.1       52    SwPowerCap   |===================             |
    3400.499     1162     989.1       52    SwPowerCap   |===================             |
    3450.653     1162     989.1       52    SwPowerCap   |===================             |
    3501.639     1162     988.5       52    SwPowerCap   |===================             |
    3551.845     1162     988.5       52    SwPowerCap   |===================             |
    3602.824     1162     989.7       52    SwPowerCap   |===================             |
    3653.239     1162     989.7       52    SwPowerCap   |===================             |
    3704.189     1200     990.7       53    SwPowerCap   |====================            |
    3754.641     1200     990.7       53    SwPowerCap   |====================            |
    3805.618     1170     987.4       53    SwPowerCap   |===================             |
    3856.018     1170     987.4       53    SwPowerCap   |===================             |
    3907.039     1192     988.2       53    SwPowerCap   |===================             |
    3957.460     1192     988.2       53    SwPowerCap   |===================             |
    4008.169     1207     988.3       53    SwPowerCap   |====================            |
    4058.512     1207     988.3       53    SwPowerCap   |====================            |
    4109.381     1170     988.7       53    SwPowerCap   |===================             |
Average Runtime: 835.668 us
Average Throughput: 1315.73 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4050.662 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3958 J (avg 977.3 W over window)
SM Clock: avg 1305.2 MHz sd 79.0 MHz min 1237 MHz max 1965 MHz
Power: avg 893.7 W min 212.202 W max 1012.24 W
Temp: avg 54.5 C min 39 C max 56 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.235     1965     212.2       39          none   |================================|
      82.614     1387     267.6       48          none   |=======================         |
     133.579     1387     267.6       48          none   |=======================         |
     184.282     1327     372.0       49    SwPowerCap   |======================          |
     235.235     1327     372.0       49    SwPowerCap   |======================          |
     286.008     1312     449.2       51    SwPowerCap   |=====================           |
     336.977     1312     449.2       51    SwPowerCap   |=====================           |
     387.689     1357     535.3       53    SwPowerCap   |======================          |
     438.861     1357     535.3       53    SwPowerCap   |======================          |
     489.857     1305     619.4       53    SwPowerCap   |=====================           |
     540.860     1305     619.4       53    SwPowerCap   |=====================           |
     591.617     1237     695.0       53    SwPowerCap   |====================            |
     642.624     1237     695.0       53    SwPowerCap   |====================            |
     693.376     1275     756.7       54    SwPowerCap   |=====================           |
     744.479     1275     756.7       54    SwPowerCap   |=====================           |
     795.260     1275     847.6       54    SwPowerCap   |=====================           |
     846.373     1275     847.6       54    SwPowerCap   |=====================           |
     897.230     1282     920.7       54    SwPowerCap   |=====================           |
     948.380     1282     920.7       54    SwPowerCap   |=====================           |
     999.224     1275     979.2       55    SwPowerCap   |=====================           |
    1050.250     1275     979.2       55    SwPowerCap   |=====================           |
    1101.127     1342    1012.2       56    SwPowerCap   |======================          |
    1152.317     1342    1012.2       56    SwPowerCap   |======================          |
    1203.334     1282     999.3       55    SwPowerCap   |=====================           |
    1253.456     1282     999.3       55    SwPowerCap   |=====================           |
    1304.371     1267    1002.7       55    SwPowerCap   |=====================           |
    1355.589     1267    1002.7       55    SwPowerCap   |=====================           |
    1406.498     1267     994.7       55    SwPowerCap   |=====================           |
    1456.633     1267     994.7       55    SwPowerCap   |=====================           |
    1507.765     1267     988.5       55    SwPowerCap   |=====================           |
    1558.923     1267     988.5       55    SwPowerCap   |=====================           |
    1609.804     1297     990.8       55    SwPowerCap   |=====================           |
    1660.869     1297     990.8       55    SwPowerCap   |=====================           |
    1711.872     1297     991.6       55    SwPowerCap   |=====================           |
    1762.961     1297     991.6       55    SwPowerCap   |=====================           |
    1813.897     1312     993.0       55    SwPowerCap   |=====================           |
    1865.047     1312     993.0       55    SwPowerCap   |=====================           |
    1915.959     1312     994.4       55    SwPowerCap   |=====================           |
    1966.182     1312     994.4       55    SwPowerCap   |=====================           |
    2016.638     1305     994.9       55    SwPowerCap   |=====================           |
    2067.012     1305     994.9       55    SwPowerCap   |=====================           |
    2118.030     1297     989.4       55    SwPowerCap   |=====================           |
    2168.363     1297     989.4       55    SwPowerCap   |=====================           |
    2219.386     1312     990.6       55    SwPowerCap   |=====================           |
    2270.426     1312     990.6       55    SwPowerCap   |=====================           |
    2321.538     1290     988.0       55    SwPowerCap   |=====================           |
    2372.636     1290     988.0       55    SwPowerCap   |=====================           |
    2423.663     1297     988.8       55    SwPowerCap   |=====================           |
    2473.971     1297     988.8       55    SwPowerCap   |=====================           |
    2524.943     1297     989.4       56    SwPowerCap   |=====================           |
    2575.155     1312     989.4       56    SwPowerCap   |=====================           |
    2626.189     1312     989.1       55    SwPowerCap   |=====================           |
    2676.422     1290     989.4       55    SwPowerCap   |=====================           |
    2727.265     1290     989.4       56    SwPowerCap   |=====================           |
    2778.342     1297     988.4       56    SwPowerCap   |=====================           |
    2829.233     1297     988.4       56    SwPowerCap   |=====================           |
    2880.369     1282     988.3       56    SwPowerCap   |=====================           |
    2931.249     1282     988.3       56    SwPowerCap   |=====================           |
    2982.383     1297     986.9       56    SwPowerCap   |=====================           |
    3033.456     1297     986.9       56    SwPowerCap   |=====================           |
    3084.466     1282     988.1       56    SwPowerCap   |=====================           |
    3135.368     1282     988.1       56    SwPowerCap   |=====================           |
    3185.555     1282     988.7       56    SwPowerCap   |=====================           |
    3236.528     1282     988.7       56    SwPowerCap   |=====================           |
    3287.615     1290     988.2       56    SwPowerCap   |=====================           |
    3338.365     1290     988.2       56    SwPowerCap   |=====================           |
    3389.361     1282     987.9       56    SwPowerCap   |=====================           |
    3440.187     1282     987.9       56    SwPowerCap   |=====================           |
    3490.316     1312     989.9       56    SwPowerCap   |=====================           |
    3541.190     1312     989.9       56    SwPowerCap   |=====================           |
    3592.189     1282     989.9       56    SwPowerCap   |=====================           |
    3642.945     1282     989.9       56    SwPowerCap   |=====================           |
    3693.940     1297     990.1       56    SwPowerCap   |=====================           |
    3744.894     1297     990.1       56    SwPowerCap   |=====================           |
    3795.800     1297     989.9       56    SwPowerCap   |=====================           |
    3846.697     1297     989.9       56    SwPowerCap   |=====================           |
    3897.583     1305     990.6       56    SwPowerCap   |=====================           |
    3948.614     1305     990.6       56    SwPowerCap   |=====================           |
    3999.523     1282     989.5       56    SwPowerCap   |=====================           |
Average Runtime: 812.527 us
Average Throughput: 1353.2 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4138.739 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4105 J (avg 992.0 W over window)
SM Clock: avg 1251.5 MHz sd 149.0 MHz min 1110 MHz max 1965 MHz
Power: avg 893.3 W min 220.323 W max 1015.87 W
Temp: avg 51.1 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.387     1965     220.3       35          none   |================================|
      73.684     1965     269.7       35          none   |================================|
     124.871     1965     269.7       35          none   |================================|
     176.056     1357     359.0       45    SwPowerCap   |======================          |
     226.254     1357     359.0       45    SwPowerCap   |======================          |
     277.291     1267     428.2       46    SwPowerCap   |=====================           |
     328.469     1267     428.2       46    SwPowerCap   |=====================           |
     379.477     1297     521.0       48    SwPowerCap   |=====================           |
     429.650     1297     521.0       48    SwPowerCap   |=====================           |
     479.924     1305     586.8       49    SwPowerCap   |=====================           |
     531.031     1305     586.8       49    SwPowerCap   |=====================           |
     581.162     1110     676.0       50    SwPowerCap   |==================              |
     632.260     1110     676.0       50    SwPowerCap   |==================              |
     683.511     1192     749.3       50    SwPowerCap   |===================             |
     733.622     1192     749.3       50    SwPowerCap   |===================             |
     784.806     1140     824.3       50    SwPowerCap   |===================             |
     835.016     1140     824.3       50    SwPowerCap   |===================             |
     886.076     1185     897.5       50    SwPowerCap   |===================             |
     936.440     1185     897.5       50    SwPowerCap   |===================             |
     987.505     1290     973.6       51    SwPowerCap   |=====================           |
    1038.019     1290     973.6       51    SwPowerCap   |=====================           |
    1088.984     1170    1015.9       51    SwPowerCap   |===================             |
    1140.166     1170    1015.9       51    SwPowerCap   |===================             |
    1191.093     1275    1001.0       51    SwPowerCap   |=====================           |
    1241.461     1275    1001.0       51    SwPowerCap   |=====================           |
    1292.482     1170    1001.2       52    SwPowerCap   |===================             |
    1342.822     1170    1001.2       52    SwPowerCap   |===================             |
    1393.715     1290     996.7       51    SwPowerCap   |=====================           |
    1443.989     1290     996.7       51    SwPowerCap   |=====================           |
    1494.879     1237     994.5       52    SwPowerCap   |====================            |
    1545.076     1237     994.5       52    SwPowerCap   |====================            |
    1595.961     1200     990.7       52    SwPowerCap   |====================            |
    1646.147     1200     990.7       52    SwPowerCap   |====================            |
    1696.991     1185     993.3       52    SwPowerCap   |===================             |
    1747.436     1222     993.3       52    SwPowerCap   |====================            |
    1798.372     1222     990.5       52    SwPowerCap   |====================            |
    1849.076     1170     993.0       52    SwPowerCap   |===================             |
    1900.146     1170     993.0       52    SwPowerCap   |===================             |
    1950.592     1237     991.5       52    SwPowerCap   |====================            |
    2001.567     1237     991.5       52    SwPowerCap   |====================            |
    2051.993     1237     989.2       52    SwPowerCap   |====================            |
    2102.996     1237     989.2       52    SwPowerCap   |====================            |
    2153.500     1260     991.5       52    SwPowerCap   |=====================           |
    2204.482     1260     991.5       52    SwPowerCap   |=====================           |
    2255.122     1170     990.1       53    SwPowerCap   |===================             |
    2306.119     1170     990.1       53    SwPowerCap   |===================             |
    2356.526     1275     991.3       52    SwPowerCap   |=====================           |
    2407.432     1275     991.3       52    SwPowerCap   |=====================           |
    2458.624     1207     992.0       53    SwPowerCap   |====================            |
    2509.543     1207     992.0       53    SwPowerCap   |====================            |
    2559.665     1275     992.5       53    SwPowerCap   |=====================           |
    2610.583     1275     992.5       53    SwPowerCap   |=====================           |
    2661.672     1170     992.9       53    SwPowerCap   |===================             |
    2712.648     1170     992.9       53    SwPowerCap   |===================             |
    2763.774     1237     992.9       53    SwPowerCap   |====================            |
    2814.773     1237     992.9       53    SwPowerCap   |====================            |
    2865.177     1170     992.6       53    SwPowerCap   |===================             |
    2916.273     1170     992.6       53    SwPowerCap   |===================             |
    2967.491     1237     993.1       53    SwPowerCap   |====================            |
    3017.988     1237     993.1       53    SwPowerCap   |====================            |
    3068.991     1237     992.7       53    SwPowerCap   |====================            |
    3120.076     1237     992.7       53    SwPowerCap   |====================            |
    3171.200     1200     990.2       53    SwPowerCap   |====================            |
    3222.134     1200     990.2       53    SwPowerCap   |====================            |
    3273.252     1267     989.3       53    SwPowerCap   |=====================           |
    3324.333     1267     989.3       53    SwPowerCap   |=====================           |
    3375.440     1237     991.5       53    SwPowerCap   |====================            |
    3426.429     1237     991.5       53    SwPowerCap   |====================            |
    3477.535     1177     987.7       53    SwPowerCap   |===================             |
    3528.675     1177     987.7       53    SwPowerCap   |===================             |
    3579.854     1177     989.1       54    SwPowerCap   |===================             |
    3631.097     1177     989.1       54    SwPowerCap   |===================             |
    3682.104     1230     989.5       53    SwPowerCap   |====================            |
    3733.306     1230     989.5       53    SwPowerCap   |====================            |
    3784.298     1170     989.5       53    SwPowerCap   |===================             |
    3835.316     1170     989.5       53    SwPowerCap   |===================             |
    3885.512     1275     988.2       53    SwPowerCap   |=====================           |
    3936.616     1275     988.2       53    SwPowerCap   |=====================           |
    3986.840     1237     989.5       54    SwPowerCap   |====================            |
    4037.177     1237     989.5       54    SwPowerCap   |====================            |
    4087.381     1170     990.6       54    SwPowerCap   |===================             |
Average Runtime: 822.85 us
Average Throughput: 1336.22 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4108.549 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4037 J (avg 982.8 W over window)
SM Clock: avg 1310.4 MHz sd 130.0 MHz min 1237 MHz max 1965 MHz
Power: avg 893.7 W min 239.351 W max 1014.36 W
Temp: avg 54.7 C min 39 C max 57 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.705     1965     239.4       39          none   |================================|
      56.212     1965     277.3       39          none   |================================|
     106.329     1965     277.3       39          none   |================================|
     157.162     1305     349.5       49          none   |=====================           |
     207.351     1305     349.5       49          none   |=====================           |
     258.226     1305     425.9       50    SwPowerCap   |=====================           |
     308.440     1305     425.9       50    SwPowerCap   |=====================           |
     359.322     1312     520.2       52    SwPowerCap   |=====================           |
     409.578     1312     520.2       52    SwPowerCap   |=====================           |
     460.498     1305     598.4       52    SwPowerCap   |=====================           |
     510.600     1305     598.4       52    SwPowerCap   |=====================           |
     561.497     1237     672.4       53    SwPowerCap   |====================            |
     611.973     1237     672.4       53    SwPowerCap   |====================            |
     662.923     1260     745.4       53    SwPowerCap   |=====================           |
     713.332     1260     745.4       53    SwPowerCap   |=====================           |
     764.135     1290     818.7       54    SwPowerCap   |=====================           |
     814.339     1290     818.7       54    SwPowerCap   |=====================           |
     865.104     1282     893.8       54    SwPowerCap   |=====================           |
     915.327     1282     893.8       54    SwPowerCap   |=====================           |
     966.124     1275     951.5       54    SwPowerCap   |=====================           |
    1016.850     1275     951.5       54    SwPowerCap   |=====================           |
    1067.610     1305    1014.4       55    SwPowerCap   |=====================           |
    1117.781     1305    1014.4       55    SwPowerCap   |=====================           |
    1168.673     1275     999.1       55    SwPowerCap   |=====================           |
    1219.045     1275     999.1       55    SwPowerCap   |=====================           |
    1269.920     1290     995.9       55    SwPowerCap   |=====================           |
    1320.384     1290     995.9       55    SwPowerCap   |=====================           |
    1371.345     1275     990.3       55    SwPowerCap   |=====================           |
    1421.697     1275     990.3       55    SwPowerCap   |=====================           |
    1472.630     1327     987.4       55    SwPowerCap   |======================          |
    1522.997     1327     987.4       55    SwPowerCap   |======================          |
    1573.950     1267     986.8       55    SwPowerCap   |=====================           |
    1624.336     1267     986.8       55    SwPowerCap   |=====================           |
    1675.269     1275     988.3       56    SwPowerCap   |=====================           |
    1725.610     1275     988.3       56    SwPowerCap   |=====================           |
    1776.473     1342     990.4       56    SwPowerCap   |======================          |
    1826.748     1342     990.4       56    SwPowerCap   |======================          |
    1877.528     1297     991.1       56    SwPowerCap   |=====================           |
    1927.845     1297     991.1       56    SwPowerCap   |=====================           |
    1978.601     1275     991.1       56    SwPowerCap   |=====================           |
    2029.580     1275     991.1       56    SwPowerCap   |=====================           |
    2080.391     1327     990.9       56    SwPowerCap   |======================          |
    2130.651     1327     990.9       56    SwPowerCap   |======================          |
    2181.477     1267     993.4       57    SwPowerCap   |=====================           |
    2231.645     1267     993.4       57    SwPowerCap   |=====================           |
    2282.596     1275     993.9       56    SwPowerCap   |=====================           |
    2332.928     1267     993.9       56    SwPowerCap   |=====================           |
    2383.874     1267     995.0       56    SwPowerCap   |=====================           |
    2434.355     1275     995.4       56    SwPowerCap   |=====================           |
    2485.257     1275     995.4       56    SwPowerCap   |=====================           |
    2535.635     1275     993.3       56    SwPowerCap   |=====================           |
    2586.523     1275     993.3       56    SwPowerCap   |=====================           |
    2636.833     1290     994.2       56    SwPowerCap   |=====================           |
    2687.648     1290     994.2       56    SwPowerCap   |=====================           |
    2737.934     1320     993.4       56    SwPowerCap   |=====================           |
    2788.758     1320     993.4       56    SwPowerCap   |=====================           |
    2838.961     1290     996.3       57    SwPowerCap   |=====================           |
    2889.752     1290     996.3       57    SwPowerCap   |=====================           |
    2939.911     1275     997.4       57    SwPowerCap   |=====================           |
    2990.674     1275     997.4       57    SwPowerCap   |=====================           |
    3041.161     1282     996.2       57    SwPowerCap   |=====================           |
    3091.901     1282     996.2       57    SwPowerCap   |=====================           |
    3142.208     1275     994.5       57    SwPowerCap   |=====================           |
    3193.039     1275     994.5       57    SwPowerCap   |=====================           |
    3243.181     1267     995.0       57    SwPowerCap   |=====================           |
    3294.094     1267     995.0       57    SwPowerCap   |=====================           |
    3345.289     1305     994.3       57    SwPowerCap   |=====================           |
    3396.182     1305     994.3       57    SwPowerCap   |=====================           |
    3447.314     1267     995.9       57    SwPowerCap   |=====================           |
    3498.236     1267     995.9       57    SwPowerCap   |=====================           |
    3549.283     1275     995.0       57    SwPowerCap   |=====================           |
    3600.353     1275     995.0       57    SwPowerCap   |=====================           |
    3651.432     1267     996.5       57    SwPowerCap   |=====================           |
    3702.433     1267     996.5       57    SwPowerCap   |=====================           |
    3753.559     1282     995.8       57    SwPowerCap   |=====================           |
    3804.664     1282     995.8       57    SwPowerCap   |=====================           |
    3854.946     1275     991.7       57    SwPowerCap   |=====================           |
    3905.098     1275     991.7       57    SwPowerCap   |=====================           |
    3955.237     1267     991.2       57    SwPowerCap   |=====================           |
    4006.227     1267     991.2       57    SwPowerCap   |=====================           |
    4057.292     1275     992.8       57    SwPowerCap   |=====================           |
Average Runtime: 816.021 us
Average Throughput: 1347.41 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4033.385 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4012 J (avg 994.9 W over window)
SM Clock: avg 1258.7 MHz sd 127.7 MHz min 1147 MHz max 1965 MHz
Power: avg 881.9 W min 164.128 W max 1001.56 W
Temp: avg 48.4 C min 31 C max 51 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.259     1965     164.1       31          none   |================================|
      72.274     1965     164.1       31          none   |================================|
     122.333     1357     249.1       39          none   |======================          |
     173.333     1357     249.1       39          none   |======================          |
     224.387     1297     336.2       41    SwPowerCap   |=====================           |
     275.403     1297     336.2       41    SwPowerCap   |=====================           |
     326.395     1335     426.5       43    SwPowerCap   |======================          |
     376.582     1335     426.5       43    SwPowerCap   |======================          |
     427.625     1365     514.7       45    SwPowerCap   |======================          |
     478.715     1365     514.7       45    SwPowerCap   |======================          |
     529.784     1365     605.5       46    SwPowerCap   |======================          |
     579.866     1365     605.5       46    SwPowerCap   |======================          |
     630.961     1147     684.4       46    SwPowerCap   |===================             |
     681.922     1147     684.4       46    SwPowerCap   |===================             |
     733.004     1237     761.3       47    SwPowerCap   |====================            |
     783.952     1237     761.3       47    SwPowerCap   |====================            |
     835.016     1237     841.7       48    SwPowerCap   |====================            |
     886.029     1252     919.4       48    SwPowerCap   |====================            |
     937.036     1252     919.4       48    SwPowerCap   |====================            |
     988.027     1237    1000.4       49    SwPowerCap   |====================            |
    1038.541     1237    1000.4       49    SwPowerCap   |====================            |
    1089.534     1200    1001.6       49    SwPowerCap   |====================            |
    1140.475     1200    1001.6       49    SwPowerCap   |====================            |
    1191.475     1185     998.5       50    SwPowerCap   |===================             |
    1242.399     1185     998.5       50    SwPowerCap   |===================             |
    1293.394     1207     994.3       49    SwPowerCap   |====================            |
    1343.493     1207     994.3       49    SwPowerCap   |====================            |
    1394.420     1237     988.9       49    SwPowerCap   |====================            |
    1445.379     1237     988.9       49    SwPowerCap   |====================            |
    1496.244     1245     985.4       50    SwPowerCap   |====================            |
    1547.212     1245     985.4       50    SwPowerCap   |====================            |
    1598.134     1237     987.6       50    SwPowerCap   |====================            |
    1649.164     1237     987.6       50    SwPowerCap   |====================            |
    1700.039     1170     992.3       50    SwPowerCap   |===================             |
    1751.029     1170     992.3       50    SwPowerCap   |===================             |
    1802.004     1237     991.4       50    SwPowerCap   |====================            |
    1852.943     1237     991.4       50    SwPowerCap   |====================            |
    1903.980     1260     991.6       50    SwPowerCap   |=====================           |
    1954.891     1260     991.6       50    SwPowerCap   |=====================           |
    2005.637     1297     990.1       50    SwPowerCap   |=====================           |
    2056.429     1297     990.1       50    SwPowerCap   |=====================           |
    2107.327     1335     989.5       51    SwPowerCap   |======================          |
    2158.201     1335     989.5       51    SwPowerCap   |======================          |
    2209.155     1297     990.8       50    SwPowerCap   |=====================           |
    2260.085     1297     990.8       50    SwPowerCap   |=====================           |
    2310.979     1200     992.1       50    SwPowerCap   |====================            |
    2362.038     1200     992.1       50    SwPowerCap   |====================            |
    2412.882     1200     993.6       50    SwPowerCap   |====================            |
    2463.866     1200     993.6       50    SwPowerCap   |====================            |
    2514.680     1170     993.1       50    SwPowerCap   |===================             |
    2565.620     1170     993.1       50    SwPowerCap   |===================             |
    2616.271     1185     990.1       50    SwPowerCap   |===================             |
    2666.362     1185     990.1       50    SwPowerCap   |===================             |
    2717.021     1185     990.1       50    SwPowerCap   |===================             |
    2768.030     1185     990.1       50    SwPowerCap   |===================             |
    2818.773     1192     991.3       50    SwPowerCap   |===================             |
    2869.885     1192     991.3       50    SwPowerCap   |===================             |
    2920.636     1185     994.3       50    SwPowerCap   |===================             |
    2971.754     1185     994.3       50    SwPowerCap   |===================             |
    3022.687     1170     992.0       50    SwPowerCap   |===================             |
    3072.878     1170     992.0       50    SwPowerCap   |===================             |
    3123.712     1305     990.3       50    SwPowerCap   |=====================           |
    3173.954     1305     990.3       50    SwPowerCap   |=====================           |
    3224.815     1200     991.4       50    SwPowerCap   |====================            |
    3274.929     1200     991.4       50    SwPowerCap   |====================            |
    3325.738     1222     990.2       50    SwPowerCap   |====================            |
    3375.831     1222     990.2       50    SwPowerCap   |====================            |
    3426.639     1305     989.8       50    SwPowerCap   |=====================           |
    3476.737     1305     989.8       50    SwPowerCap   |=====================           |
    3527.559     1237     990.3       51    SwPowerCap   |====================            |
    3577.742     1237     990.3       51    SwPowerCap   |====================            |
    3628.511     1237     991.6       51    SwPowerCap   |====================            |
    3678.726     1237     991.6       51    SwPowerCap   |====================            |
    3729.428     1237     991.5       51    SwPowerCap   |====================            |
    3779.676     1237     991.5       51    SwPowerCap   |====================            |
    3830.395     1170     990.8       50    SwPowerCap   |===================             |
    3880.462     1170     990.8       50    SwPowerCap   |===================             |
    3931.178     1237     988.8       50    SwPowerCap   |====================            |
    3982.241     1237     988.8       50    SwPowerCap   |====================            |
Average Runtime: 808.36 us
Average Throughput: 1360.17 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4184.458 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4145 J (avg 990.7 W over window)
SM Clock: avg 1285.7 MHz sd 108.9 MHz min 1222 MHz max 1965 MHz
Power: avg 898.1 W min 230.801 W max 1007.12 W
Temp: avg 58.7 C min 42 C max 62 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.355     1965     230.8       42          none   |================================|
      66.626     1762     288.4       51          none   |=============================   |
     117.669     1762     288.4       51          none   |=============================   |
     168.674     1290     362.0       52    SwPowerCap   |=====================           |
     219.755     1290     362.0       52    SwPowerCap   |=====================           |
     270.738     1297     443.6       54    SwPowerCap   |=====================           |
     321.861     1297     443.6       54    SwPowerCap   |=====================           |
     372.793     1297     546.9       55    SwPowerCap   |=====================           |
     423.743     1297     546.9       55    SwPowerCap   |=====================           |
     474.808     1290     626.8       56    SwPowerCap   |=====================           |
     525.755     1290     626.8       56    SwPowerCap   |=====================           |
     576.888     1222     694.3       56    SwPowerCap   |====================            |
     627.817     1222     694.3       56    SwPowerCap   |====================            |
     678.915     1230     765.2       56    SwPowerCap   |====================            |
     729.983     1230     765.2       56    SwPowerCap   |====================            |
     780.979     1252     838.5       57    SwPowerCap   |====================            |
     832.080     1252     838.5       57    SwPowerCap   |====================            |
     883.115     1267     910.0       57    SwPowerCap   |=====================           |
     934.138     1267     910.0       57    SwPowerCap   |=====================           |
     985.061     1260     983.0       58    SwPowerCap   |=====================           |
    1035.513     1260     983.0       58    SwPowerCap   |=====================           |
    1086.430     1297    1007.1       58    SwPowerCap   |=====================           |
    1137.409     1297    1007.1       58    SwPowerCap   |=====================           |
    1188.427     1252     998.1       58    SwPowerCap   |====================            |
    1239.504     1252     998.1       58    SwPowerCap   |====================            |
    1290.542     1252     995.6       59    SwPowerCap   |====================            |
    1341.545     1252     995.6       59    SwPowerCap   |====================            |
    1392.622     1275     990.8       59    SwPowerCap   |=====================           |
    1443.577     1275     990.8       59    SwPowerCap   |=====================           |
    1494.642     1252     984.5       59    SwPowerCap   |====================            |
    1545.668     1252     984.5       59    SwPowerCap   |====================            |
    1596.669     1282     987.3       59    SwPowerCap   |=====================           |
    1647.705     1282     987.3       59    SwPowerCap   |=====================           |
    1698.763     1260     990.0       59    SwPowerCap   |=====================           |
    1749.752     1260     990.0       59    SwPowerCap   |=====================           |
    1800.694     1252     990.9       59    SwPowerCap   |====================            |
    1851.705     1252     990.9       59    SwPowerCap   |====================            |
    1902.589     1267     993.1       60    SwPowerCap   |=====================           |
    1953.603     1267     993.1       60    SwPowerCap   |=====================           |
    2004.592     1290     993.1       60    SwPowerCap   |=====================           |
    2055.594     1290     993.1       60    SwPowerCap   |=====================           |
    2106.643     1275     992.2       60    SwPowerCap   |=====================           |
    2157.517     1275     992.2       60    SwPowerCap   |=====================           |
    2208.599     1282     991.1       60    SwPowerCap   |=====================           |
    2259.371     1267     991.1       60    SwPowerCap   |=====================           |
    2310.527     1267     990.6       60    SwPowerCap   |=====================           |
    2361.313     1252     991.6       60    SwPowerCap   |====================            |
    2411.514     1252     991.6       60    SwPowerCap   |====================            |
    2462.376     1252     992.3       60    SwPowerCap   |====================            |
    2512.624     1252     992.3       60    SwPowerCap   |====================            |
    2563.514     1267     992.0       60    SwPowerCap   |=====================           |
    2613.810     1267     992.0       60    SwPowerCap   |=====================           |
    2664.747     1260     991.0       60    SwPowerCap   |=====================           |
    2715.007     1260     991.0       60    SwPowerCap   |=====================           |
    2765.891     1267     991.5       60    SwPowerCap   |=====================           |
    2816.171     1267     991.5       60    SwPowerCap   |=====================           |
    2867.053     1275     990.3       61    SwPowerCap   |=====================           |
    2917.461     1275     990.3       61    SwPowerCap   |=====================           |
    2968.419     1252     988.3       61    SwPowerCap   |====================            |
    3018.770     1252     988.3       61    SwPowerCap   |====================            |
    3069.648     1267     989.3       61    SwPowerCap   |=====================           |
    3119.821     1267     989.3       61    SwPowerCap   |=====================           |
    3170.611     1260     990.0       61    SwPowerCap   |=====================           |
    3221.767     1260     990.0       61    SwPowerCap   |=====================           |
    3272.591     1290     992.1       61    SwPowerCap   |=====================           |
    3323.648     1290     992.1       61    SwPowerCap   |=====================           |
    3374.394     1267     991.0       61    SwPowerCap   |=====================           |
    3424.544     1267     991.0       61    SwPowerCap   |=====================           |
    3475.279     1252     991.1       61    SwPowerCap   |====================            |
    3525.402     1252     991.1       61    SwPowerCap   |====================            |
    3576.169     1252     990.2       61    SwPowerCap   |====================            |
    3626.314     1252     990.2       61    SwPowerCap   |====================            |
    3677.189     1260     990.8       61    SwPowerCap   |=====================           |
    3727.478     1260     990.8       61    SwPowerCap   |=====================           |
    3778.333     1267     991.5       61    SwPowerCap   |=====================           |
    3828.722     1267     991.5       61    SwPowerCap   |=====================           |
    3879.642     1252     991.4       61    SwPowerCap   |====================            |
    3929.967     1252     991.4       61    SwPowerCap   |====================            |
    3980.881     1260     993.1       62    SwPowerCap   |=====================           |
    4031.434     1260     993.1       62    SwPowerCap   |=====================           |
    4082.332     1252     992.5       62    SwPowerCap   |====================            |
    4133.519     1252     992.5       62    SwPowerCap   |====================            |
Average Runtime: 832.508 us
Average Throughput: 1320.72 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4114.166 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4091 J (avg 994.4 W over window)
SM Clock: avg 1246.6 MHz sd 123.5 MHz min 1147 MHz max 1965 MHz
Power: avg 889.4 W min 211.51 W max 998.938 W
Temp: avg 49.9 C min 34 C max 53 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.648     1965     211.5       34          none   |================================|
      55.251     1965     211.5       34          none   |================================|
     106.166     1350     297.0       43    SwPowerCap   |======================          |
     157.153     1350     297.0       43    SwPowerCap   |======================          |
     208.165     1297     380.4       44    SwPowerCap   |=====================           |
     259.067     1297     380.4       44    SwPowerCap   |=====================           |
     310.109     1342     462.0       46    SwPowerCap   |======================          |
     361.172     1342     462.0       46    SwPowerCap   |======================          |
     412.204     1237     548.2       48    SwPowerCap   |====================            |
     463.233     1237     548.2       48    SwPowerCap   |====================            |
     514.360     1147     624.1       47    SwPowerCap   |===================             |
     565.417     1147     624.1       47    SwPowerCap   |===================             |
     616.425     1185     701.6       48    SwPowerCap   |===================             |
     667.468     1185     701.6       48    SwPowerCap   |===================             |
     718.474     1185     775.7       48    SwPowerCap   |===================             |
     769.539     1185     775.7       48    SwPowerCap   |===================             |
     820.440     1185     850.2       49    SwPowerCap   |===================             |
     871.268     1185     850.2       49    SwPowerCap   |===================             |
     922.150     1267     924.1       49    SwPowerCap   |=====================           |
     972.938     1267     924.1       49    SwPowerCap   |=====================           |
    1023.656     1207     998.9       50    SwPowerCap   |====================            |
    1074.491     1207     998.9       50    SwPowerCap   |====================            |
    1124.652     1215     997.9       50    SwPowerCap   |====================            |
    1175.552     1215     997.9       50    SwPowerCap   |====================            |
    1225.723     1207     994.6       50    SwPowerCap   |====================            |
    1276.609     1207     994.6       50    SwPowerCap   |====================            |
    1326.781     1237     991.1       50    SwPowerCap   |====================            |
    1377.661     1237     991.1       50    SwPowerCap   |====================            |
    1427.867     1200     984.1       50    SwPowerCap   |====================            |
    1478.724     1200     984.1       50    SwPowerCap   |====================            |
    1528.889     1185     986.6       50    SwPowerCap   |===================             |
    1579.795     1185     986.6       50    SwPowerCap   |===================             |
    1630.905     1177     989.8       51    SwPowerCap   |===================             |
    1681.771     1177     989.8       51    SwPowerCap   |===================             |
    1732.857     1275     990.7       51    SwPowerCap   |=====================           |
    1783.771     1275     990.7       51    SwPowerCap   |=====================           |
    1833.922     1207     994.2       51    SwPowerCap   |====================            |
    1884.736     1207     994.2       51    SwPowerCap   |====================            |
    1934.950     1185     994.5       51    SwPowerCap   |===================             |
    1985.740     1185     994.5       51    SwPowerCap   |===================             |
    2035.930     1222     994.6       51    SwPowerCap   |====================            |
    2086.696     1222     994.6       51    SwPowerCap   |====================            |
    2136.916     1260     993.2       51    SwPowerCap   |=====================           |
    2187.661     1260     993.2       51    SwPowerCap   |=====================           |
    2237.869     1267     992.2       51    SwPowerCap   |=====================           |
    2288.694     1267     992.2       51    SwPowerCap   |=====================           |
    2338.918     1185     992.8       51    SwPowerCap   |===================             |
    2389.783     1185     992.8       51    SwPowerCap   |===================             |
    2439.961     1192     992.9       51    SwPowerCap   |===================             |
    2490.855     1192     992.9       51    SwPowerCap   |===================             |
    2541.122     1230     993.0       52    SwPowerCap   |====================            |
    2592.007     1230     993.0       52    SwPowerCap   |====================            |
    2642.138     1200     994.0       52    SwPowerCap   |====================            |
    2693.033     1200     994.0       52    SwPowerCap   |====================            |
    2743.316     1237     991.0       51    SwPowerCap   |====================            |
    2794.204     1237     991.0       51    SwPowerCap   |====================            |
    2844.577     1215     988.4       52    SwPowerCap   |====================            |
    2895.459     1215     988.4       52    SwPowerCap   |====================            |
    2945.746     1222     988.3       52    SwPowerCap   |====================            |
    2996.530     1222     988.3       52    SwPowerCap   |====================            |
    3047.323     1170     988.9       52    SwPowerCap   |===================             |
    3098.124     1170     988.9       52    SwPowerCap   |===================             |
    3149.300     1282     988.1       52    SwPowerCap   |=====================           |
    3200.176     1282     988.1       52    SwPowerCap   |=====================           |
    3251.325     1237     990.0       52    SwPowerCap   |====================            |
    3302.110     1237     990.0       52    SwPowerCap   |====================            |
    3352.398     1305     988.2       52    SwPowerCap   |=====================           |
    3403.205     1297     988.2       52    SwPowerCap   |=====================           |
    3454.370     1297     989.1       52    SwPowerCap   |=====================           |
    3505.078     1170     990.4       52    SwPowerCap   |===================             |
    3555.426     1170     990.4       53    SwPowerCap   |===================             |
    3606.257     1230     990.3       52    SwPowerCap   |====================            |
    3656.742     1230     990.3       52    SwPowerCap   |====================            |
    3707.629     1260     992.7       52    SwPowerCap   |=====================           |
    3757.921     1260     992.7       52    SwPowerCap   |=====================           |
    3808.829     1215     992.9       52    SwPowerCap   |====================            |
    3859.125     1215     992.9       52    SwPowerCap   |====================            |
    3910.027     1297     992.8       53    SwPowerCap   |=====================           |
    3961.160     1297     992.8       53    SwPowerCap   |=====================           |
    4012.063     1192     993.2       53    SwPowerCap   |===================             |
    4063.198     1192     993.2       53    SwPowerCap   |===================             |
Average Runtime: 817.178 us
Average Throughput: 1345.5 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4220.043 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4140 J (avg 981.1 W over window)
SM Clock: avg 1176.1 MHz sd 134.1 MHz min 1110 MHz max 1965 MHz
Power: avg 887.7 W min 212.379 W max 1001.14 W
Temp: avg 50.3 C min 34 C max 52 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.794     1965     212.4       34          none   |================================|
      54.384     1965     212.4       34          none   |================================|
     105.506     1455     278.1       38          none   |========================        |
     155.761     1455     278.1       38          none   |========================        |
     206.053     1177     364.4       44    SwPowerCap   |===================             |
     257.211     1177     364.4       44    SwPowerCap   |===================             |
     307.617     1170     445.6       46    SwPowerCap   |===================             |
     358.801     1170     445.6       46    SwPowerCap   |===================             |
     408.971     1237     535.7       47    SwPowerCap   |====================            |
     460.117     1237     535.7       47    SwPowerCap   |====================            |
     510.255     1125     614.1       48    SwPowerCap   |==================              |
     561.342     1125     614.1       48    SwPowerCap   |==================              |
     612.483     1117     703.6       48    SwPowerCap   |==================              |
     663.532     1117     703.6       48    SwPowerCap   |==================              |
     713.742     1125     777.9       49    SwPowerCap   |==================              |
     764.645     1125     777.9       49    SwPowerCap   |==================              |
     815.039     1110     850.8       50    SwPowerCap   |==================              |
     865.868     1110     850.8       50    SwPowerCap   |==================              |
     916.189     1170     926.0       50    SwPowerCap   |===================             |
     967.110     1170     926.0       50    SwPowerCap   |===================             |
    1018.041     1170    1001.0       51    SwPowerCap   |===================             |
    1068.860     1170    1001.0       51    SwPowerCap   |===================             |
    1119.244     1132    1001.1       51    SwPowerCap   |==================              |
    1170.180     1132    1001.1       51    SwPowerCap   |==================              |
    1221.289     1155     993.9       51    SwPowerCap   |===================             |
    1272.427     1155     993.9       51    SwPowerCap   |===================             |
    1323.467     1132     991.6       51    SwPowerCap   |==================              |
    1374.572     1132     991.6       51    SwPowerCap   |==================              |
    1424.731     1155     985.9       52    SwPowerCap   |===================             |
    1474.921     1155     985.9       52    SwPowerCap   |===================             |
    1525.237     1155     982.4       52    SwPowerCap   |===================             |
    1575.356     1155     982.4       52    SwPowerCap   |===================             |
    1625.664     1155     987.7       52    SwPowerCap   |===================             |
    1676.782     1155     987.7       52    SwPowerCap   |===================             |
    1726.953     1147     988.1       52    SwPowerCap   |===================             |
    1778.123     1147     988.1       52    SwPowerCap   |===================             |
    1829.179     1132     989.3       52    SwPowerCap   |==================              |
    1880.351     1132     989.3       52    SwPowerCap   |==================              |
    1931.452     1140     989.7       52    SwPowerCap   |===================             |
    1981.651     1140     989.7       52    SwPowerCap   |===================             |
    2032.007     1155     988.8       52    SwPowerCap   |===================             |
    2083.115     1155     988.8       52    SwPowerCap   |===================             |
    2134.245     1162     988.1       52    SwPowerCap   |===================             |
    2185.265     1132     988.1       52    SwPowerCap   |==================              |
    2236.359     1132     988.6       52    SwPowerCap   |==================              |
    2286.622     1140     988.4       52    SwPowerCap   |===================             |
    2337.641     1140     988.4       52    SwPowerCap   |===================             |
    2388.772     1147     988.6       52    SwPowerCap   |===================             |
    2439.772     1147     988.6       52    SwPowerCap   |===================             |
    2490.812     1162     988.3       52    SwPowerCap   |===================             |
    2541.873     1162     988.3       52    SwPowerCap   |===================             |
    2592.883     1140     986.9       52    SwPowerCap   |===================             |
    2643.944     1140     986.9       52    SwPowerCap   |===================             |
    2695.036     1147     986.6       52    SwPowerCap   |===================             |
    2746.112     1147     986.6       52    SwPowerCap   |===================             |
    2797.109     1155     987.3       52    SwPowerCap   |===================             |
    2848.178     1155     987.3       52    SwPowerCap   |===================             |
    2899.304     1155     986.2       52    SwPowerCap   |===================             |
    2950.324     1155     986.2       52    SwPowerCap   |===================             |
    3001.398     1147     986.0       52    SwPowerCap   |===================             |
    3052.377     1147     986.0       52    SwPowerCap   |===================             |
    3103.517     1147     985.5       52    SwPowerCap   |===================             |
    3154.524     1147     985.5       52    SwPowerCap   |===================             |
    3205.595     1162     985.9       52    SwPowerCap   |===================             |
    3256.678     1162     985.9       52    SwPowerCap   |===================             |
    3307.000     1117     986.3       52    SwPowerCap   |==================              |
    3358.222     1117     986.3       52    SwPowerCap   |==================              |
    3409.336     1132     985.8       52    SwPowerCap   |==================              |
    3460.403     1132     985.8       52    SwPowerCap   |==================              |
    3510.557     1155     986.3       52    SwPowerCap   |===================             |
    3561.735     1155     986.3       52    SwPowerCap   |===================             |
    3612.020     1162     986.5       52    SwPowerCap   |===================             |
    3662.183     1162     986.5       52    SwPowerCap   |===================             |
    3712.511     1147     986.7       52    SwPowerCap   |===================             |
    3762.782     1147     986.7       52    SwPowerCap   |===================             |
    3812.919     1162     986.6       52    SwPowerCap   |===================             |
    3864.038     1162     986.6       52    SwPowerCap   |===================             |
    3915.111     1132     986.1       52    SwPowerCap   |==================              |
    3966.104     1132     986.1       52    SwPowerCap   |==================              |
    4016.247     1147     986.7       52    SwPowerCap   |===================             |
    4067.349     1147     986.7       52    SwPowerCap   |===================             |
    4118.476     1162     986.9       52    SwPowerCap   |===================             |
    4169.526     1162     986.9       52    SwPowerCap   |===================             |
Average Runtime: 844.676 us
Average Throughput: 1301.7 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4226.557 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4184 J (avg 990.1 W over window)
SM Clock: avg 1232.3 MHz sd 169.2 MHz min 1005 MHz max 1965 MHz
Power: avg 894.1 W min 225.429 W max 1009.4 W
Temp: avg 51.5 C min 36 C max 54 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.480     1965     225.4       36          none   |================================|
      58.356     1965     225.4       36          none   |================================|
     109.074     1965     293.2       44          none   |================================|
     159.974     1965     293.2       44          none   |================================|
     210.562     1267     379.9       46    SwPowerCap   |=====================           |
     261.720     1267     379.9       46    SwPowerCap   |=====================           |
     311.996     1185     461.3       48    SwPowerCap   |===================             |
     363.110     1185     461.3       48    SwPowerCap   |===================             |
     413.568     1237     546.0       49    SwPowerCap   |====================            |
     464.712     1237     546.0       49    SwPowerCap   |====================            |
     515.608     1260     633.1       50    SwPowerCap   |=====================           |
     566.655     1260     633.1       50    SwPowerCap   |=====================           |
     617.389     1005     698.4       49    SwPowerCap   |================                |
     668.402     1005     698.4       49    SwPowerCap   |================                |
     719.049     1192     770.3       50    SwPowerCap   |===================             |
     770.146     1192     770.3       50    SwPowerCap   |===================             |
     820.486     1185     842.9       50    SwPowerCap   |===================             |
     871.586     1185     842.9       50    SwPowerCap   |===================             |
     921.979     1215     917.1       51    SwPowerCap   |====================            |
     972.989     1215     917.1       51    SwPowerCap   |====================            |
    1023.544     1192     991.9       51    SwPowerCap   |===================             |
    1074.446     1192     991.9       51    SwPowerCap   |===================             |
    1124.908     1215    1009.4       51    SwPowerCap   |====================            |
    1175.836     1170    1009.4       51    SwPowerCap   |===================             |
    1226.517     1170    1001.8       51    SwPowerCap   |===================             |
    1277.452     1170     999.0       51    SwPowerCap   |===================             |
    1328.591     1170     999.0       51    SwPowerCap   |===================             |
    1379.542     1230     994.1       52    SwPowerCap   |====================            |
    1430.777     1230     994.1       52    SwPowerCap   |====================            |
    1481.781     1162     985.1       52    SwPowerCap   |===================             |
    1532.921     1162     985.1       52    SwPowerCap   |===================             |
    1584.094     1222     992.1       52    SwPowerCap   |====================            |
    1635.460     1222     992.1       52    SwPowerCap   |====================            |
    1685.837     1185     994.8       52    SwPowerCap   |===================             |
    1736.160     1185     994.8       52    SwPowerCap   |===================             |
    1786.504     1215     998.1       52    SwPowerCap   |====================            |
    1836.869     1215     998.1       52    SwPowerCap   |====================            |
    1888.168     1222     997.1       52    SwPowerCap   |====================            |
    1939.461     1222     997.1       52    SwPowerCap   |====================            |
    1989.753     1192     996.8       52    SwPowerCap   |===================             |
    2040.656     1192     996.8       52    SwPowerCap   |===================             |
    2090.988     1207     994.6       53    SwPowerCap   |====================            |
    2141.329     1207     994.6       53    SwPowerCap   |====================            |
    2191.598     1215     994.6       53    SwPowerCap   |====================            |
    2242.079     1215     994.6       53    SwPowerCap   |====================            |
    2292.386     1170     996.6       53    SwPowerCap   |===================             |
    2343.665     1170     996.6       53    SwPowerCap   |===================             |
    2393.915     1185     994.7       53    SwPowerCap   |===================             |
    2445.046     1185     994.7       53    SwPowerCap   |===================             |
    2495.471     1170     995.7       53    SwPowerCap   |===================             |
    2546.712     1170     995.7       53    SwPowerCap   |===================             |
    2597.074     1192     995.0       53    SwPowerCap   |===================             |
    2648.329     1192     995.0       53    SwPowerCap   |===================             |
    2698.698     1170     994.9       53    SwPowerCap   |===================             |
    2749.839     1170     994.9       53    SwPowerCap   |===================             |
    2800.131     1170     994.0       53    SwPowerCap   |===================             |
    2851.234     1170     994.0       53    SwPowerCap   |===================             |
    2901.639     1192     993.2       53    SwPowerCap   |===================             |
    2952.683     1192     993.2       53    SwPowerCap   |===================             |
    3003.339     1207     992.3       53    SwPowerCap   |====================            |
    3054.319     1207     992.3       53    SwPowerCap   |====================            |
    3105.114     1230     992.3       53    SwPowerCap   |====================            |
    3156.046     1230     992.3       53    SwPowerCap   |====================            |
    3206.634     1185     992.5       53    SwPowerCap   |===================             |
    3257.723     1185     992.5       53    SwPowerCap   |===================             |
    3308.369     1192     991.3       53    SwPowerCap   |===================             |
    3359.486     1192     991.3       53    SwPowerCap   |===================             |
    3410.109     1207     992.0       54    SwPowerCap   |====================            |
    3461.301     1207     992.0       54    SwPowerCap   |====================            |
    3512.155     1207     993.9       54    SwPowerCap   |====================            |
    3563.320     1207     993.9       54    SwPowerCap   |====================            |
    3614.142     1192     994.7       54    SwPowerCap   |===================             |
    3665.296     1192     994.7       54    SwPowerCap   |===================             |
    3716.101     1222     994.8       54    SwPowerCap   |====================            |
    3767.216     1222     994.8       54    SwPowerCap   |====================            |
    3817.913     1185     994.9       54    SwPowerCap   |===================             |
    3869.053     1185     994.9       54    SwPowerCap   |===================             |
    3919.721     1185     995.3       54    SwPowerCap   |===================             |
    3970.717     1185     995.3       54    SwPowerCap   |===================             |
    4021.843     1222     995.7       54    SwPowerCap   |====================            |
    4073.071     1222     995.7       54    SwPowerCap   |====================            |
    4123.840     1192     995.9       54    SwPowerCap   |===================             |
    4174.757     1192     995.9       54    SwPowerCap   |===================             |
Average Runtime: 843.682 us
Average Throughput: 1303.23 TFLOP/s
```

</details>

### 16384x16384x16384

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5660.771 ms (111 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5645 J (avg 997.3 W over window)
SM Clock: avg 1120.8 MHz sd 145.4 MHz min 967 MHz max 1965 MHz
Power: avg 922.2 W min 209.093 W max 1010.53 W
Temp: avg 55.6 C min 40 C max 58 C
Throttle: SwPowerCap

Trace (111 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.147     1965     209.1       40          none   |================================|
      51.571     1965     251.8       46          none   |================================|
     102.472     1965     251.8       46          none   |================================|
     155.342     1117     334.5       50    SwPowerCap   |==================              |
     206.135     1117     334.5       50    SwPowerCap   |==================              |
     258.048     1155     423.6       51    SwPowerCap   |===================             |
     308.886     1155     423.6       51    SwPowerCap   |===================             |
     362.781     1042     506.8       52    SwPowerCap   |=================               |
     413.643     1042     506.8       52    SwPowerCap   |=================               |
     464.408     1125     586.5       53    SwPowerCap   |==================              |
     515.219     1125     586.5       53    SwPowerCap   |==================              |
     565.907     1140     673.5       54    SwPowerCap   |===================             |
     616.709     1140     673.5       54    SwPowerCap   |===================             |
     667.472      967     749.2       53    SwPowerCap   |================                |
     718.287      967     749.2       53    SwPowerCap   |================                |
     769.095     1125     823.6       54    SwPowerCap   |==================              |
     819.908     1125     823.6       54    SwPowerCap   |==================              |
     870.722     1117     899.5       55    SwPowerCap   |==================              |
     921.540     1117     899.5       55    SwPowerCap   |==================              |
     972.480     1095     973.0       55    SwPowerCap   |==================              |
    1023.416     1095     973.0       55    SwPowerCap   |==================              |
    1074.111     1125    1010.5       55    SwPowerCap   |==================              |
    1124.948     1125    1010.5       55    SwPowerCap   |==================              |
    1175.772     1080    1006.4       55    SwPowerCap   |==================              |
    1226.534     1080    1006.4       55    SwPowerCap   |==================              |
    1277.366     1140    1002.3       55    SwPowerCap   |===================             |
    1328.181     1140    1002.3       55    SwPowerCap   |===================             |
    1379.041     1110     994.6       55    SwPowerCap   |==================              |
    1429.859     1110     994.6       55    SwPowerCap   |==================              |
    1480.655     1072     995.9       56    SwPowerCap   |=================               |
    1531.462     1072     995.9       56    SwPowerCap   |=================               |
    1582.194     1140     989.4       56    SwPowerCap   |===================             |
    1632.974     1140     989.4       56    SwPowerCap   |===================             |
    1683.740     1110     990.8       55    SwPowerCap   |==================              |
    1734.561     1110     990.8       55    SwPowerCap   |==================              |
    1785.403     1102     996.0       56    SwPowerCap   |==================              |
    1836.216     1102     996.0       56    SwPowerCap   |==================              |
    1887.069     1102     992.2       56    SwPowerCap   |==================              |
    1938.042     1102     992.2       56    SwPowerCap   |==================              |
    1988.864     1117     991.5       56    SwPowerCap   |==================              |
    2039.727     1117     991.5       56    SwPowerCap   |==================              |
    2090.545     1147     995.2       56    SwPowerCap   |===================             |
    2141.341     1147     995.2       56    SwPowerCap   |===================             |
    2192.174     1020    1000.6       57    SwPowerCap   |=================               |
    2243.910     1020    1000.6       57    SwPowerCap   |=================               |
    2294.845     1095     996.0       56    SwPowerCap   |==================              |
    2347.636     1110     996.0       56    SwPowerCap   |==================              |
    2403.565     1110     997.1       56    SwPowerCap   |==================              |
    2456.488     1147     998.9       56    SwPowerCap   |===================             |
    2507.316     1147     998.9       56    SwPowerCap   |===================             |
    2558.162     1110     998.6       56    SwPowerCap   |==================              |
    2608.906     1110     998.6       56    SwPowerCap   |==================              |
    2659.827     1132    1000.1       57    SwPowerCap   |==================              |
    2710.592     1132    1000.1       57    SwPowerCap   |==================              |
    2761.411     1065     999.5       56    SwPowerCap   |=================               |
    2812.217     1065     999.5       56    SwPowerCap   |=================               |
    2863.041     1102     999.3       56    SwPowerCap   |==================              |
    2913.927     1102     999.3       56    SwPowerCap   |==================              |
    2964.912     1087    1001.4       56    SwPowerCap   |==================              |
    3015.767     1087    1001.4       56    SwPowerCap   |==================              |
    3066.529     1080     998.0       56    SwPowerCap   |==================              |
    3117.355     1080     998.0       56    SwPowerCap   |==================              |
    3168.107     1102     992.4       56    SwPowerCap   |==================              |
    3218.996     1102     992.4       56    SwPowerCap   |==================              |
    3269.702     1095     996.4       57    SwPowerCap   |==================              |
    3320.611     1095     996.4       57    SwPowerCap   |==================              |
    3371.279     1110     995.5       57    SwPowerCap   |==================              |
    3422.253     1110     995.5       57    SwPowerCap   |==================              |
    3473.001      997     994.6       56    SwPowerCap   |================                |
    3523.845      997     994.6       56    SwPowerCap   |================                |
    3574.580     1035     993.7       57    SwPowerCap   |=================               |
    3625.421     1035     993.7       57    SwPowerCap   |=================               |
    3676.186     1110     991.0       57    SwPowerCap   |==================              |
    3727.048     1110     991.0       57    SwPowerCap   |==================              |
    3777.856     1125     991.8       57    SwPowerCap   |==================              |
    3828.705     1125     991.8       57    SwPowerCap   |==================              |
    3879.535     1050     992.4       57    SwPowerCap   |=================               |
    3930.496     1050     992.4       57    SwPowerCap   |=================               |
    3981.302     1095     991.9       57    SwPowerCap   |==================              |
    4032.102     1095     991.9       57    SwPowerCap   |==================              |
    4083.966     1102     994.6       57    SwPowerCap   |==================              |
    4134.797     1102     994.6       57    SwPowerCap   |==================              |
    4185.667     1057     994.9       57    SwPowerCap   |=================               |
    4236.420     1057     994.9       57    SwPowerCap   |=================               |
    4287.272     1087     995.5       57    SwPowerCap   |==================              |
    4338.082     1087     995.5       57    SwPowerCap   |==================              |
    4388.963     1102     996.5       57    SwPowerCap   |==================              |
    4439.840     1102     996.5       57    SwPowerCap   |==================              |
    4490.680     1095     996.1       57    SwPowerCap   |==================              |
    4541.516     1095     996.1       57    SwPowerCap   |==================              |
    4592.335     1095     997.3       57    SwPowerCap   |==================              |
    4643.210     1095     997.3       57    SwPowerCap   |==================              |
    4694.046     1095     998.6       57    SwPowerCap   |==================              |
    4744.907     1095     998.6       57    SwPowerCap   |==================              |
    4795.765     1125     999.1       57    SwPowerCap   |==================              |
    4846.674     1125     999.1       57    SwPowerCap   |==================              |
    4897.565     1095     999.3       57    SwPowerCap   |==================              |
    4948.514     1095     999.3       57    SwPowerCap   |==================              |
    4999.416     1147     998.9       58    SwPowerCap   |===================             |
    5050.352     1042     998.9       58    SwPowerCap   |=================               |
    5101.259     1042     998.5       57    SwPowerCap   |=================               |
    5152.091     1132     998.5       57    SwPowerCap   |==================              |
    5203.070     1132     997.7       58    SwPowerCap   |==================              |
    5253.883     1095     997.4       57    SwPowerCap   |==================              |
    5304.808     1095     997.4       57    SwPowerCap   |==================              |
    5355.603     1095     997.3       57    SwPowerCap   |==================              |
    5406.535     1095     997.3       57    SwPowerCap   |==================              |
    5457.410     1132     999.2       58    SwPowerCap   |==================              |
    5508.250     1132     999.2       58    SwPowerCap   |==================              |
    5559.152     1087     998.7       58    SwPowerCap   |==================              |
    5609.918     1087     998.7       58    SwPowerCap   |==================              |
Average Runtime: 6774.14 us
Average Throughput: 1298.48 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 6224.569 ms (122 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 6225 J (avg 1000.2 W over window)
SM Clock: avg 1045.5 MHz sd 163.7 MHz min 825 MHz max 1965 MHz
Power: avg 926.0 W min 203.574 W max 1016.27 W
Temp: avg 43.5 C min 28 C max 46 C
Throttle: SwPowerCap

Trace (122 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.097     1965     203.6       28          none   |================================|
      51.818     1965     208.7       28          none   |================================|
     102.730     1965     208.7       28          none   |================================|
     153.514     1035     304.8       37    SwPowerCap   |=================               |
     204.333     1035     304.8       37    SwPowerCap   |=================               |
     255.017     1275     376.1       36    SwPowerCap   |=====================           |
     305.907     1275     376.1       36    SwPowerCap   |=====================           |
     356.667     1065     470.5       38    SwPowerCap   |=================               |
     407.573     1065     470.5       38    SwPowerCap   |=================               |
     458.393     1035     558.0       39    SwPowerCap   |=================               |
     509.284     1027     558.0       39    SwPowerCap   |=================               |
     559.956     1027     634.0       40    SwPowerCap   |=================               |
     610.836     1147     634.0       40    SwPowerCap   |===================             |
     661.551     1147     713.1       41    SwPowerCap   |===================             |
     711.598      907     713.1       41    SwPowerCap   |===============                 |
     762.344      907     793.8       41    SwPowerCap   |===============                 |
     813.182     1020     867.7       41    SwPowerCap   |=================               |
     863.878     1020     867.7       41    SwPowerCap   |=================               |
     914.780      915     957.4       42    SwPowerCap   |===============                 |
     965.506      915     957.4       42    SwPowerCap   |===============                 |
    1016.315     1027    1016.3       42    SwPowerCap   |=================               |
    1066.967     1027    1016.3       42    SwPowerCap   |=================               |
    1117.708     1042    1001.3       42    SwPowerCap   |=================               |
    1168.406     1042    1001.3       42    SwPowerCap   |=================               |
    1219.016     1012    1006.0       43    SwPowerCap   |================                |
    1269.815     1012    1006.0       43    SwPowerCap   |================                |
    1320.511      975     997.8       43    SwPowerCap   |================                |
    1371.366      975     997.8       43    SwPowerCap   |================                |
    1422.080     1027     989.8       43    SwPowerCap   |=================               |
    1479.027     1027     989.8       43    SwPowerCap   |=================               |
    1529.752     1095    1000.2       44    SwPowerCap   |==================              |
    1580.623     1095    1000.2       44    SwPowerCap   |==================              |
    1631.306      855     997.0       43    SwPowerCap   |==============                  |
    1682.230      855     997.0       43    SwPowerCap   |==============                  |
    1733.009     1065     997.6       43    SwPowerCap   |=================               |
    1783.849     1065     997.6       43    SwPowerCap   |=================               |
    1834.514     1020     996.8       43    SwPowerCap   |=================               |
    1885.293     1020     996.8       43    SwPowerCap   |=================               |
    1935.947     1005     992.9       43    SwPowerCap   |================                |
    1986.816     1005     992.9       43    SwPowerCap   |================                |
    2037.555      975     994.7       44    SwPowerCap   |================                |
    2088.368      975     994.7       44    SwPowerCap   |================                |
    2139.039     1050     996.8       44    SwPowerCap   |=================               |
    2189.732     1050     996.8       44    SwPowerCap   |=================               |
    2241.386      900     991.7       43    SwPowerCap   |===============                 |
    2292.170      900     991.7       43    SwPowerCap   |===============                 |
    2344.931      997     988.1       44    SwPowerCap   |================                |
    2396.663      997     988.1       44    SwPowerCap   |================                |
    2457.433     1095     990.6       44    SwPowerCap   |==================              |
    2508.182     1095     990.6       44    SwPowerCap   |==================              |
    2558.927      915     985.1       43    SwPowerCap   |===============                 |
    2609.818      915     985.1       43    SwPowerCap   |===============                 |
    2660.569      982     986.6       43    SwPowerCap   |================                |
    2711.564     1050     986.6       43    SwPowerCap   |=================               |
    2762.254     1050     990.9       44    SwPowerCap   |=================               |
    2813.017      825     990.9       44    SwPowerCap   |=============                   |
    2863.692      825     989.2       44    SwPowerCap   |=============                   |
    2914.580     1012     991.0       44    SwPowerCap   |================                |
    2965.258     1012     991.0       44    SwPowerCap   |================                |
    3016.115     1170     993.2       45    SwPowerCap   |===================             |
    3066.801     1170     993.2       45    SwPowerCap   |===================             |
    3117.566      952     993.3       45    SwPowerCap   |================                |
    3168.254      952     993.3       45    SwPowerCap   |================                |
    3218.959      975     996.2       44    SwPowerCap   |================                |
    3269.706      975     996.2       44    SwPowerCap   |================                |
    3320.539      937    1000.1       45    SwPowerCap   |===============                 |
    3371.284      937    1000.1       45    SwPowerCap   |===============                 |
    3422.092     1035     999.5       45    SwPowerCap   |=================               |
    3472.844     1035     999.5       45    SwPowerCap   |=================               |
    3523.696     1080     997.9       45    SwPowerCap   |==================              |
    3574.399     1080     997.9       45    SwPowerCap   |==================              |
    3625.298     1065     999.9       45    SwPowerCap   |=================               |
    3675.956     1065     999.9       45    SwPowerCap   |=================               |
    3726.924      967    1000.4       45    SwPowerCap   |================                |
    3777.640      967    1000.4       45    SwPowerCap   |================                |
    3828.512     1035    1003.3       45    SwPowerCap   |=================               |
    3879.227     1035    1003.3       45    SwPowerCap   |=================               |
    3930.126      922    1004.6       45    SwPowerCap   |===============                 |
    3982.959      922    1004.6       45    SwPowerCap   |===============                 |
    4033.738     1095     998.7       45    SwPowerCap   |==================              |
    4084.557     1095     998.7       45    SwPowerCap   |==================              |
    4135.263     1087     997.9       45    SwPowerCap   |==================              |
    4186.105     1087     997.9       45    SwPowerCap   |==================              |
    4237.879     1125     998.2       45    SwPowerCap   |==================              |
    4289.731     1125     998.2       45    SwPowerCap   |==================              |
    4343.466     1042     999.1       45    SwPowerCap   |=================               |
    4394.407     1042     999.1       45    SwPowerCap   |=================               |
    4445.131     1080    1003.4       46    SwPowerCap   |==================              |
    4496.060     1080    1003.4       46    SwPowerCap   |==================              |
    4546.841      967    1002.1       45    SwPowerCap   |================                |
    4597.740      967    1002.1       45    SwPowerCap   |================                |
    4648.508     1095    1000.3       45    SwPowerCap   |==================              |
    4699.456     1095    1000.3       45    SwPowerCap   |==================              |
    4750.198     1027    1000.9       45    SwPowerCap   |=================               |
    4801.093     1027    1000.9       45    SwPowerCap   |=================               |
    4851.885      982     999.5       45    SwPowerCap   |================                |
    4902.777      982     999.5       45    SwPowerCap   |================                |
    4953.566     1110    1002.1       46    SwPowerCap   |==================              |
    5004.490     1110    1002.1       46    SwPowerCap   |==================              |
    5055.284      997    1002.3       46    SwPowerCap   |================                |
    5106.120      997    1002.3       46    SwPowerCap   |================                |
    5156.902      960    1000.7       46    SwPowerCap   |================                |
    5207.678      960    1000.7       46    SwPowerCap   |================                |
    5258.391     1072    1002.1       46    SwPowerCap   |=================               |
    5309.251     1072    1002.1       46    SwPowerCap   |=================               |
    5359.953     1012    1002.2       46    SwPowerCap   |================                |
    5410.858     1012    1002.2       46    SwPowerCap   |================                |
    5461.588     1080     997.9       46    SwPowerCap   |==================              |
    5512.499     1080     997.9       46    SwPowerCap   |==================              |
    5563.270     1087     998.6       46    SwPowerCap   |==================              |
    5614.226     1005     998.6       46    SwPowerCap   |================                |
    5664.955     1005    1000.5       46    SwPowerCap   |================                |
    5715.894      967    1000.5       46    SwPowerCap   |================                |
    5767.653      967    1001.1       46    SwPowerCap   |================                |
    5818.499     1050    1000.0       46    SwPowerCap   |=================               |
    5869.159     1050    1000.0       46    SwPowerCap   |=================               |
    5920.010      990     998.6       46    SwPowerCap   |================                |
    5970.718      990     998.6       46    SwPowerCap   |================                |
    6021.582     1012     998.7       46    SwPowerCap   |================                |
    6072.316     1012     998.7       46    SwPowerCap   |================                |
    6123.086     1050     998.7       46    SwPowerCap   |=================               |
    6173.805     1050     998.7       46    SwPowerCap   |=================               |
Average Runtime: 7376.9 us
Average Throughput: 1192.38 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5997.012 ms (117 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5927 J (avg 988.5 W over window)
SM Clock: avg 1067.4 MHz sd 163.4 MHz min 780 MHz max 1965 MHz
Power: avg 919.8 W min 202.416 W max 1017.93 W
Temp: avg 45.7 C min 30 C max 48 C
Throttle: SwPowerCap

Trace (117 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.189     1965     202.4       30          none   |================================|
      51.769     1965     251.8       37          none   |================================|
     102.696     1965     251.8       37          none   |================================|
     153.488      982     334.8       39    SwPowerCap   |================                |
     204.471      982     334.8       39    SwPowerCap   |================                |
     255.275      982     419.3       40    SwPowerCap   |================                |
     306.171      982     419.3       40    SwPowerCap   |================                |
     356.909      967     504.6       41    SwPowerCap   |================                |
     407.852      967     504.6       41    SwPowerCap   |================                |
     458.648     1125     590.6       43    SwPowerCap   |==================              |
     508.834     1125     590.6       43    SwPowerCap   |==================              |
     559.637      990     658.4       43    SwPowerCap   |================                |
     610.689      990     658.4       43    SwPowerCap   |================                |
     661.478     1057     746.4       44    SwPowerCap   |=================               |
     712.383     1057     746.4       44    SwPowerCap   |=================               |
     763.338      952     817.6       44    SwPowerCap   |================                |
     814.226      952     817.6       44    SwPowerCap   |================                |
     878.213     1125     903.8       44    SwPowerCap   |==================              |
     929.042     1125     903.8       44    SwPowerCap   |==================              |
     979.964     1080     981.5       45    SwPowerCap   |==================              |
    1030.691     1080     981.5       45    SwPowerCap   |==================              |
    1081.541     1087    1017.9       44    SwPowerCap   |==================              |
    1132.260     1087    1017.9       44    SwPowerCap   |==================              |
    1183.045     1087    1011.5       45    SwPowerCap   |==================              |
    1233.821     1087    1011.5       45    SwPowerCap   |==================              |
    1286.610     1050    1000.2       45    SwPowerCap   |=================               |
    1337.450     1050    1000.2       45    SwPowerCap   |=================               |
    1388.263     1035     997.7       45    SwPowerCap   |=================               |
    1439.083     1035     997.7       45    SwPowerCap   |=================               |
    1489.925     1125     991.7       46    SwPowerCap   |==================              |
    1540.757     1125     991.7       46    SwPowerCap   |==================              |
    1591.621     1072     992.8       46    SwPowerCap   |=================               |
    1642.453     1072     992.8       46    SwPowerCap   |=================               |
    1693.324     1087     999.3       46    SwPowerCap   |==================              |
    1744.337     1117     999.3       46    SwPowerCap   |==================              |
    1798.331     1117     985.5       45    SwPowerCap   |==================              |
    1849.100     1027     989.6       46    SwPowerCap   |=================               |
    1900.129     1027     989.6       46    SwPowerCap   |=================               |
    1950.913     1050     987.1       46    SwPowerCap   |=================               |
    2001.937     1050     987.1       46    SwPowerCap   |=================               |
    2052.706     1072     987.7       46    SwPowerCap   |=================               |
    2103.646     1072     987.7       46    SwPowerCap   |=================               |
    2154.380     1072     990.1       46    SwPowerCap   |=================               |
    2205.319     1072     990.1       46    SwPowerCap   |=================               |
    2256.067     1087     990.3       46    SwPowerCap   |==================              |
    2306.986     1087     990.3       46    SwPowerCap   |==================              |
    2357.771     1050     985.5       46    SwPowerCap   |=================               |
    2408.784     1050     985.5       46    SwPowerCap   |=================               |
    2459.564      967     990.7       46    SwPowerCap   |================                |
    2510.634      967     990.7       46    SwPowerCap   |================                |
    2561.394     1080     989.5       47    SwPowerCap   |==================              |
    2612.463     1080     989.5       47    SwPowerCap   |==================              |
    2663.234     1050     980.7       46    SwPowerCap   |=================               |
    2714.262     1050     980.7       46    SwPowerCap   |=================               |
    2765.147     1072     991.9       46    SwPowerCap   |=================               |
    2816.126     1072     991.9       46    SwPowerCap   |=================               |
    2866.848     1095    1002.9       47    SwPowerCap   |==================              |
    2917.836     1095    1002.9       47    SwPowerCap   |==================              |
    2968.598      810     990.9       45    SwPowerCap   |=============                   |
    3019.615      810     990.9       45    SwPowerCap   |=============                   |
    3071.418      810     984.6       47    SwPowerCap   |=============                   |
    3122.357      810     984.6       47    SwPowerCap   |=============                   |
    3175.147     1057     984.0       46    SwPowerCap   |=================               |
    3227.086     1057     984.0       46    SwPowerCap   |=================               |
    3278.858     1035     985.6       46    SwPowerCap   |=================               |
    3329.715     1035     985.6       46    SwPowerCap   |=================               |
    3380.383     1020     988.5       46    SwPowerCap   |=================               |
    3431.225     1020     988.5       46    SwPowerCap   |=================               |
    3481.969     1080     986.4       47    SwPowerCap   |==================              |
    3532.775     1080     986.4       47    SwPowerCap   |==================              |
    3583.604     1080     986.8       47    SwPowerCap   |==================              |
    3634.445     1080     986.8       47    SwPowerCap   |==================              |
    3685.317     1020     990.2       47    SwPowerCap   |=================               |
    3736.321     1020     990.2       47    SwPowerCap   |=================               |
    3787.137     1042     990.6       47    SwPowerCap   |=================               |
    3837.967     1042     990.6       47    SwPowerCap   |=================               |
    3888.790     1012     978.5       47    SwPowerCap   |================                |
    3939.616     1012     978.5       47    SwPowerCap   |================                |
    3990.399     1065     984.3       47    SwPowerCap   |=================               |
    4041.208     1065     984.3       47    SwPowerCap   |=================               |
    4092.073      885     992.0       47    SwPowerCap   |==============                  |
    4142.775      885     992.0       47    SwPowerCap   |==============                  |
    4193.528     1117    1000.4       48    SwPowerCap   |==================              |
    4244.311     1117    1000.4       48    SwPowerCap   |==================              |
    4295.019      780     987.3       46    SwPowerCap   |=============                   |
    4345.845     1072     987.3       46    SwPowerCap   |=================               |
    4396.600     1072     985.2       47    SwPowerCap   |=================               |
    4447.462     1102     985.2       47    SwPowerCap   |==================              |
    4498.253     1102     987.6       47    SwPowerCap   |==================              |
    4549.062     1087     987.5       47    SwPowerCap   |==================              |
    4599.904     1087     987.5       48    SwPowerCap   |==================              |
    4650.776     1110     985.8       48    SwPowerCap   |==================              |
    4701.548     1110     985.8       48    SwPowerCap   |==================              |
    4752.529     1042     987.6       48    SwPowerCap   |=================               |
    4803.305     1042     987.6       48    SwPowerCap   |=================               |
    4854.108     1080     990.5       48    SwPowerCap   |==================              |
    4904.984     1080     990.5       48    SwPowerCap   |==================              |
    4955.752      967     988.0       48    SwPowerCap   |================                |
    5006.567      967     988.0       48    SwPowerCap   |================                |
    5058.314     1065     985.6       48    SwPowerCap   |=================               |
    5110.123     1065     985.6       48    SwPowerCap   |=================               |
    5161.903     1072     983.5       48    SwPowerCap   |=================               |
    5220.791     1072     983.5       48    SwPowerCap   |=================               |
    5273.590     1095     988.8       48    SwPowerCap   |==================              |
    5336.627     1095     988.8       48    SwPowerCap   |==================              |
    5387.355     1162     986.4       48    SwPowerCap   |===================             |
    5438.262     1162     986.4       48    SwPowerCap   |===================             |
    5489.000     1087     984.6       48    SwPowerCap   |==================              |
    5540.027     1087     984.6       48    SwPowerCap   |==================              |
    5590.753     1042     985.8       48    SwPowerCap   |=================               |
    5641.762     1042     985.8       48    SwPowerCap   |=================               |
    5692.508     1102     990.8       48    SwPowerCap   |==================              |
    5742.566     1102     990.8       48    SwPowerCap   |==================              |
    5793.273     1102     982.4       46    SwPowerCap   |==================              |
    5844.322     1102     982.4       46    SwPowerCap   |==================              |
    5895.100      885     970.6       47    SwPowerCap   |==============                  |
    5946.059      885     970.6       47    SwPowerCap   |==============                  |
Average Runtime: 7278.06 us
Average Throughput: 1208.58 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 6219.177 ms (122 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 6180 J (avg 993.7 W over window)
SM Clock: avg 1039.8 MHz sd 152.9 MHz min 892 MHz max 1965 MHz
Power: avg 924.6 W min 220.815 W max 1016.86 W
Temp: avg 42.7 C min 27 C max 46 C
Throttle: SwPowerCap

Trace (122 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.158     1965     220.8       27          none   |================================|
      51.469     1965     229.8       27          none   |================================|
     102.367     1965     229.8       27          none   |================================|
     153.230     1035     324.7       35    SwPowerCap   |=================               |
     203.997     1035     324.7       35    SwPowerCap   |=================               |
     254.847     1035     393.8       36    SwPowerCap   |=================               |
     305.568     1035     393.8       36    SwPowerCap   |=================               |
     356.406     1057     492.5       37    SwPowerCap   |=================               |
     407.163     1102     492.5       37    SwPowerCap   |==================              |
     457.966     1102     576.2       39    SwPowerCap   |==================              |
     508.715     1117     576.2       39    SwPowerCap   |==================              |
     559.629     1117     648.4       39    SwPowerCap   |==================              |
     610.322      990     648.4       39    SwPowerCap   |================                |
     661.311      990     723.6       40    SwPowerCap   |================                |
     711.943     1027     796.6       40    SwPowerCap   |=================               |
     763.612     1027     796.6       40    SwPowerCap   |=================               |
     814.736     1057     869.1       41    SwPowerCap   |=================               |
     865.584     1057     869.1       41    SwPowerCap   |=================               |
     916.226     1065     944.1       42    SwPowerCap   |=================               |
     967.097     1065     944.1       42    SwPowerCap   |=================               |
    1017.832     1035    1016.9       42    SwPowerCap   |=================               |
    1068.728     1035    1016.9       42    SwPowerCap   |=================               |
    1119.420      930    1001.7       42    SwPowerCap   |===============                 |
    1171.230      930    1001.7       42    SwPowerCap   |===============                 |
    1222.319      990     994.7       41    SwPowerCap   |================                |
    1273.058      990     994.7       41    SwPowerCap   |================                |
    1324.849      967     993.3       42    SwPowerCap   |================                |
    1375.608      967     993.3       42    SwPowerCap   |================                |
    1426.192      990     985.3       42    SwPowerCap   |================                |
    1476.995      990     985.3       42    SwPowerCap   |================                |
    1527.550     1027     993.4       42    SwPowerCap   |=================               |
    1578.387     1027     993.4       42    SwPowerCap   |=================               |
    1630.043     1042     994.4       42    SwPowerCap   |=================               |
    1680.904     1042     994.4       42    SwPowerCap   |=================               |
    1731.550     1027     996.2       43    SwPowerCap   |=================               |
    1782.287     1027     996.2       43    SwPowerCap   |=================               |
    1832.888      975     997.2       43    SwPowerCap   |================                |
    1883.609      975     997.2       43    SwPowerCap   |================                |
    1934.249      990     994.4       43    SwPowerCap   |================                |
    1985.084      990     994.4       43    SwPowerCap   |================                |
    2035.686     1035     992.9       42    SwPowerCap   |=================               |
    2086.548     1035     992.9       42    SwPowerCap   |=================               |
    2137.138      982     991.1       43    SwPowerCap   |================                |
    2187.919      982     991.1       43    SwPowerCap   |================                |
    2238.620      990     995.4       43    SwPowerCap   |================                |
    2289.435      990     995.4       43    SwPowerCap   |================                |
    2340.128     1050     994.3       43    SwPowerCap   |=================               |
    2391.049     1050     994.3       43    SwPowerCap   |=================               |
    2441.673      990     997.3       44    SwPowerCap   |================                |
    2492.615      990     997.3       44    SwPowerCap   |================                |
    2543.271      990     996.3       43    SwPowerCap   |================                |
    2594.136      990     996.3       43    SwPowerCap   |================                |
    2644.745     1057     994.9       43    SwPowerCap   |=================               |
    2695.616     1057     994.9       43    SwPowerCap   |=================               |
    2746.249     1050     994.3       44    SwPowerCap   |=================               |
    2797.104     1050     994.3       44    SwPowerCap   |=================               |
    2847.732     1027     994.0       44    SwPowerCap   |=================               |
    2898.492     1027     994.0       44    SwPowerCap   |=================               |
    2949.197      990     994.1       43    SwPowerCap   |================                |
    2999.950      990     994.1       43    SwPowerCap   |================                |
    3050.724     1065     993.1       43    SwPowerCap   |=================               |
    3101.467     1065     993.1       43    SwPowerCap   |=================               |
    3152.264     1012     994.3       44    SwPowerCap   |================                |
    3202.937     1012     994.3       44    SwPowerCap   |================                |
    3253.804      937     994.9       44    SwPowerCap   |===============                 |
    3305.734      937     994.9       44    SwPowerCap   |===============                 |
    3356.621      997     993.2       44    SwPowerCap   |================                |
    3407.496      997     993.2       44    SwPowerCap   |================                |
    3458.366     1102     990.2       44    SwPowerCap   |==================              |
    3509.228      990     990.2       44    SwPowerCap   |================                |
    3560.059      990     991.2       44    SwPowerCap   |================                |
    3610.777     1050     991.2       44    SwPowerCap   |=================               |
    3661.617     1050     991.2       44    SwPowerCap   |=================               |
    3712.470     1012     992.1       44    SwPowerCap   |================                |
    3763.218     1012     992.1       44    SwPowerCap   |================                |
    3814.019      982     992.4       44    SwPowerCap   |================                |
    3864.751      982     992.4       44    SwPowerCap   |================                |
    3915.631      982     990.3       44    SwPowerCap   |================                |
    3966.463      982     990.3       44    SwPowerCap   |================                |
    4017.327      997     991.8       44    SwPowerCap   |================                |
    4068.222      997     991.8       44    SwPowerCap   |================                |
    4119.072     1042     989.4       44    SwPowerCap   |=================               |
    4169.911     1042     989.4       44    SwPowerCap   |=================               |
    4220.613     1087     992.2       45    SwPowerCap   |==================              |
    4286.614     1087     992.2       45    SwPowerCap   |==================              |
    4337.305     1035     991.3       45    SwPowerCap   |=================               |
    4388.294     1035     991.3       45    SwPowerCap   |=================               |
    4438.998     1057     991.5       45    SwPowerCap   |=================               |
    4489.997     1057     991.5       45    SwPowerCap   |=================               |
    4540.675      975     991.4       45    SwPowerCap   |================                |
    4591.719      975     991.4       45    SwPowerCap   |================                |
    4642.484     1012     992.4       45    SwPowerCap   |================                |
    4693.394     1012     992.4       45    SwPowerCap   |================                |
    4744.121     1057     991.7       45    SwPowerCap   |=================               |
    4796.024     1057     991.7       45    SwPowerCap   |=================               |
    4846.825      990     990.6       45    SwPowerCap   |================                |
    4897.736      990     990.6       45    SwPowerCap   |================                |
    4948.458      975     991.3       45    SwPowerCap   |================                |
    4999.430      975     991.3       45    SwPowerCap   |================                |
    5050.240      990     990.8       45    SwPowerCap   |================                |
    5101.194      990     990.8       45    SwPowerCap   |================                |
    5151.917      997     990.8       45    SwPowerCap   |================                |
    5202.734      997     990.8       45    SwPowerCap   |================                |
    5253.481     1065     989.4       45    SwPowerCap   |=================               |
    5304.607     1065     989.4       45    SwPowerCap   |=================               |
    5355.329     1072     990.6       45    SwPowerCap   |=================               |
    5406.348     1072     990.6       45    SwPowerCap   |=================               |
    5457.122      997     996.5       45    SwPowerCap   |================                |
    5508.092      997     996.5       45    SwPowerCap   |================                |
    5558.728      982     995.1       45    SwPowerCap   |================                |
    5609.744      982     995.1       45    SwPowerCap   |================                |
    5660.432      960     995.2       45    SwPowerCap   |================                |
    5711.385      892     995.2       45    SwPowerCap   |===============                 |
    5762.061      892     991.3       45    SwPowerCap   |===============                 |
    5812.999     1005     991.3       45    SwPowerCap   |================                |
    5863.709     1005     986.2       44    SwPowerCap   |================                |
    5914.602     1042     986.4       44    SwPowerCap   |=================               |
    5965.347     1042     986.4       45    SwPowerCap   |=================               |
    6016.165      982     990.9       46    SwPowerCap   |================                |
    6066.926      982     990.9       46    SwPowerCap   |================                |
    6117.747     1080     991.7       45    SwPowerCap   |==================              |
    6168.501     1080     991.7       45    SwPowerCap   |==================              |
Average Runtime: 7448.78 us
Average Throughput: 1180.88 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 6252.442 ms (123 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 6160 J (avg 985.2 W over window)
SM Clock: avg 1027.6 MHz sd 141.3 MHz min 870 MHz max 1965 MHz
Power: avg 929.2 W min 222.075 W max 1028.76 W
Temp: avg 52.8 C min 38 C max 55 C
Throttle: SwPowerCap

Trace (123 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.358     1965     222.1       38          none   |================================|
      56.187     1965     222.1       38          none   |================================|
     108.964     1305     323.3       46    SwPowerCap   |=====================           |
     159.569     1305     323.3       46    SwPowerCap   |=====================           |
     210.008     1305     415.1       48    SwPowerCap   |=====================           |
     260.706     1305     415.1       48    SwPowerCap   |=====================           |
     310.896     1087     497.4       48    SwPowerCap   |==================              |
     361.583     1087     497.4       48    SwPowerCap   |==================              |
     412.351     1117     572.8       50    SwPowerCap   |==================              |
     462.988     1117     572.8       50    SwPowerCap   |==================              |
     513.636     1132     659.6       51    SwPowerCap   |==================              |
     564.129     1132     659.6       51    SwPowerCap   |==================              |
     614.750      870     726.1       52    SwPowerCap   |==============                  |
     665.383      870     726.1       52    SwPowerCap   |==============                  |
     715.793     1027     808.6       51    SwPowerCap   |=================               |
     765.927     1027     808.6       51    SwPowerCap   |=================               |
     816.457     1005     880.3       52    SwPowerCap   |================                |
     867.090     1005     880.3       52    SwPowerCap   |================                |
     917.861     1020     953.0       52    SwPowerCap   |=================               |
     969.168     1020     953.0       52    SwPowerCap   |=================               |
    1019.751     1042    1028.8       52    SwPowerCap   |=================               |
    1076.496     1042    1028.8       52    SwPowerCap   |=================               |
    1127.208      892    1006.2       52    SwPowerCap   |===============                 |
    1178.311      892    1006.2       52    SwPowerCap   |===============                 |
    1228.760     1027     991.2       52    SwPowerCap   |=================               |
    1278.846     1027     991.2       52    SwPowerCap   |=================               |
    1329.159     1035     997.0       52    SwPowerCap   |=================               |
    1379.970     1035     997.0       52    SwPowerCap   |=================               |
    1440.087     1012     993.5       53    SwPowerCap   |================                |
    1490.627     1012     993.5       53    SwPowerCap   |================                |
    1541.101     1020     989.6       53    SwPowerCap   |=================               |
    1591.951     1020     989.6       53    SwPowerCap   |=================               |
    1642.623     1005     987.1       52    SwPowerCap   |================                |
    1693.488     1005     987.1       52    SwPowerCap   |================                |
    1743.970      997     989.2       53    SwPowerCap   |================                |
    1794.856      997     989.2       53    SwPowerCap   |================                |
    1845.183      952     990.1       53    SwPowerCap   |================                |
    1895.710      952     990.1       53    SwPowerCap   |================                |
    1946.086     1020     989.8       53    SwPowerCap   |=================               |
    1996.561     1020     989.8       53    SwPowerCap   |=================               |
    2047.353      997     987.6       53    SwPowerCap   |================                |
    2098.049      997     987.6       53    SwPowerCap   |================                |
    2149.055      982     988.6       53    SwPowerCap   |================                |
    2199.798      982     988.6       53    SwPowerCap   |================                |
    2250.125     1012     994.3       53    SwPowerCap   |================                |
    2300.747     1012     994.3       53    SwPowerCap   |================                |
    2351.601      997     992.0       53    SwPowerCap   |================                |
    2401.783      997     992.0       53    SwPowerCap   |================                |
    2452.327     1020     994.5       53    SwPowerCap   |=================               |
    2502.632      997     994.5       53    SwPowerCap   |================                |
    2553.333      997     992.3       53    SwPowerCap   |================                |
    2603.810     1035     992.3       53    SwPowerCap   |=================               |
    2654.056     1035     994.1       53    SwPowerCap   |=================               |
    2704.979     1035     994.1       53    SwPowerCap   |=================               |
    2755.215     1035     995.5       53    SwPowerCap   |=================               |
    2805.765     1035     995.5       53    SwPowerCap   |=================               |
    2856.343     1035     995.0       53    SwPowerCap   |=================               |
    2907.444     1012     997.9       53    SwPowerCap   |================                |
    2959.021     1012     997.9       54    SwPowerCap   |================                |
    3009.455      990     997.7       53    SwPowerCap   |================                |
    3059.817      990     997.7       53    SwPowerCap   |================                |
    3110.463      885     999.1       54    SwPowerCap   |==============                  |
    3160.982      885     999.1       54    SwPowerCap   |==============                  |
    3211.666      990     994.9       53    SwPowerCap   |================                |
    3262.349      990     994.9       53    SwPowerCap   |================                |
    3312.493      960     993.1       54    SwPowerCap   |================                |
    3363.385      960     993.1       54    SwPowerCap   |================                |
    3413.762      945     990.3       54    SwPowerCap   |===============                 |
    3463.937      945     990.3       54    SwPowerCap   |===============                 |
    3514.399     1110     993.5       54    SwPowerCap   |==================              |
    3566.128     1110     993.5       54    SwPowerCap   |==================              |
    3616.433      915     997.0       55    SwPowerCap   |===============                 |
    3667.115      915     997.0       55    SwPowerCap   |===============                 |
    3717.392      982     995.0       54    SwPowerCap   |================                |
    3767.923      982     995.0       54    SwPowerCap   |================                |
    3818.631     1012     993.9       54    SwPowerCap   |================                |
    3869.236     1012     993.9       54    SwPowerCap   |================                |
    3919.891     1042     992.5       54    SwPowerCap   |=================               |
    3970.069     1042     992.5       54    SwPowerCap   |=================               |
    4020.707     1020     991.3       53    SwPowerCap   |=================               |
    4071.568     1020     991.3       53    SwPowerCap   |=================               |
    4122.183     1012     987.3       54    SwPowerCap   |================                |
    4172.696     1012     987.3       54    SwPowerCap   |================                |
    4223.462     1050     988.6       54    SwPowerCap   |=================               |
    4274.074     1050     988.6       54    SwPowerCap   |=================               |
    4324.997     1072     991.6       55    SwPowerCap   |=================               |
    4375.845     1072     991.6       55    SwPowerCap   |=================               |
    4426.379     1005     992.6       55    SwPowerCap   |================                |
    4477.073     1005     992.6       55    SwPowerCap   |================                |
    4527.398      975     993.0       54    SwPowerCap   |================                |
    4577.807      975     993.0       54    SwPowerCap   |================                |
    4628.314     1035     984.0       54    SwPowerCap   |=================               |
    4678.934     1035     984.0       54    SwPowerCap   |=================               |
    4729.580      915     987.2       54    SwPowerCap   |===============                 |
    4780.220      915     987.2       54    SwPowerCap   |===============                 |
    4830.630      975     986.5       54    SwPowerCap   |================                |
    4881.313      975     986.5       54    SwPowerCap   |================                |
    4931.757      967     985.6       54    SwPowerCap   |================                |
    4982.461      967     985.6       54    SwPowerCap   |================                |
    5033.296      982     986.5       54    SwPowerCap   |================                |
    5085.153      982     986.5       54    SwPowerCap   |================                |
    5135.929     1005     985.4       54    SwPowerCap   |================                |
    5186.628     1005     985.4       54    SwPowerCap   |================                |
    5237.112     1012     987.5       55    SwPowerCap   |================                |
    5287.489     1012     987.5       55    SwPowerCap   |================                |
    5338.062     1027     989.2       54    SwPowerCap   |=================               |
    5388.657     1027     989.2       54    SwPowerCap   |=================               |
    5439.289      907     986.9       54    SwPowerCap   |===============                 |
    5490.068      907     986.9       54    SwPowerCap   |===============                 |
    5540.727      982     985.8       54    SwPowerCap   |================                |
    5591.329      982     985.8       54    SwPowerCap   |================                |
    5641.726      945     988.4       54    SwPowerCap   |===============                 |
    5692.238      945     988.4       54    SwPowerCap   |===============                 |
    5743.141     1005     988.5       54    SwPowerCap   |================                |
    5793.754     1005     988.5       54    SwPowerCap   |================                |
    5844.282     1042     989.2       54    SwPowerCap   |=================               |
    5895.092     1042     989.2       54    SwPowerCap   |=================               |
    5948.046     1005     988.8       55    SwPowerCap   |================                |
    5999.016     1005     988.8       55    SwPowerCap   |================                |
    6049.488      952     990.3       55    SwPowerCap   |================                |
    6101.292      952     990.3       55    SwPowerCap   |================                |
    6151.713     1027     990.2       55    SwPowerCap   |=================               |
    6202.081     1027     990.2       55    SwPowerCap   |=================               |
Average Runtime: 7529.35 us
Average Throughput: 1168.24 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 6624.082 ms (129 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 6555 J (avg 989.7 W over window)
SM Clock: avg 985.2 MHz sd 138.5 MHz min 795 MHz max 1965 MHz
Power: avg 931.9 W min 235.084 W max 1021.22 W
Temp: avg 61.1 C min 47 C max 64 C
Throttle: SwPowerCap

Trace (129 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.388     1965     235.1       47          none   |================================|
      53.225     1965     242.0       47          none   |================================|
     107.289     1057     318.5       47          none   |=================               |
     157.402     1057     318.5       55    SwPowerCap   |=================               |
     208.247     1215     424.8       55    SwPowerCap   |====================            |
     267.070     1215     424.8       56    SwPowerCap   |====================            |
     318.893     1065     489.1       57    SwPowerCap   |=================               |
     369.933     1065     489.1       57    SwPowerCap   |=================               |
     421.890     1020     571.3       58    SwPowerCap   |=================               |
     475.090     1020     571.3       58    SwPowerCap   |=================               |
     526.086     1005     667.3       59    SwPowerCap   |================                |
     577.125     1005     667.3       59    SwPowerCap   |================                |
     628.264      795     720.1       59    SwPowerCap   |=============                   |
     678.964      795     720.1       59    SwPowerCap   |=============                   |
     730.045     1065     784.3       58    SwPowerCap   |=================               |
     780.504     1065     784.3       58    SwPowerCap   |=================               |
     830.901      885     877.1       60    SwPowerCap   |==============                  |
     881.091      885     877.1       60    SwPowerCap   |==============                  |
     935.110      952     948.3       59    SwPowerCap   |================                |
     989.027      952     948.3       59    SwPowerCap   |================                |
    1043.981     1012    1021.2       60    SwPowerCap   |================                |
    1096.479     1012    1021.2       60    SwPowerCap   |================                |
    1147.161      930    1012.4       60    SwPowerCap   |===============                 |
    1199.951      930    1012.4       60    SwPowerCap   |===============                 |
    1251.258      877    1005.4       60    SwPowerCap   |==============                  |
    1303.105      877    1005.4       60    SwPowerCap   |==============                  |
    1354.540      922     998.8       60    SwPowerCap   |===============                 |
    1404.765      922     998.8       60    SwPowerCap   |===============                 |
    1455.726      975     991.1       60    SwPowerCap   |================                |
    1509.033      982     988.1       60    SwPowerCap   |================                |
    1559.912      982     988.1       60    SwPowerCap   |================                |
    1610.274      990     989.8       60    SwPowerCap   |================                |
    1660.718      990     989.8       60    SwPowerCap   |================                |
    1711.230      975     998.8       61    SwPowerCap   |================                |
    1763.089      975     998.8       61    SwPowerCap   |================                |
    1813.410      930     993.8       61    SwPowerCap   |===============                 |
    1864.365      930     993.8       61    SwPowerCap   |===============                 |
    1915.431      930     994.6       61    SwPowerCap   |===============                 |
    1970.098      930     994.6       61    SwPowerCap   |===============                 |
    2021.365      982     993.1       61    SwPowerCap   |================                |
    2072.472      982     993.1       61    SwPowerCap   |================                |
    2123.199      997     990.5       61    SwPowerCap   |================                |
    2174.521      997     990.5       61    SwPowerCap   |================                |
    2225.646      847     996.0       61    SwPowerCap   |==============                  |
    2284.626      847     996.0       61    SwPowerCap   |==============                  |
    2335.184     1005     993.7       61    SwPowerCap   |================                |
    2385.679     1005     993.7       61    SwPowerCap   |================                |
    2436.029      967     992.4       61    SwPowerCap   |================                |
    2486.906      967     992.4       61    SwPowerCap   |================                |
    2538.368      960     993.1       61    SwPowerCap   |================                |
    2589.628      960     993.1       61    SwPowerCap   |================                |
    2640.544      900     992.2       62    SwPowerCap   |===============                 |
    2690.988      900     992.2       62    SwPowerCap   |===============                 |
    2741.481      990     990.1       61    SwPowerCap   |================                |
    2791.575      990     990.1       61    SwPowerCap   |================                |
    2845.106      922     989.2       61    SwPowerCap   |===============                 |
    2895.336      922     989.2       61    SwPowerCap   |===============                 |
    2946.138     1020     992.3       62    SwPowerCap   |=================               |
    2997.634     1020     992.3       62    SwPowerCap   |=================               |
    3049.826      952     995.7       62    SwPowerCap   |================                |
    3101.318      952     995.7       62    SwPowerCap   |================                |
    3153.259      967     994.9       62    SwPowerCap   |================                |
    3205.159      967     994.9       62    SwPowerCap   |================                |
    3256.319      937     988.8       62    SwPowerCap   |===============                 |
    3307.233      952     988.8       62    SwPowerCap   |================                |
    3358.020      952     991.7       62    SwPowerCap   |================                |
    3409.212      975     991.7       62    SwPowerCap   |================                |
    3459.955      975     992.2       62    SwPowerCap   |================                |
    3510.242     1020     992.2       62    SwPowerCap   |=================               |
    3561.152     1020     994.6       62    SwPowerCap   |=================               |
    3612.288      960     997.6       62    SwPowerCap   |================                |
    3663.311      960     997.6       62    SwPowerCap   |================                |
    3713.603      975     997.6       62    SwPowerCap   |================                |
    3766.491      975     997.6       62    SwPowerCap   |================                |
    3817.375      975     998.9       62    SwPowerCap   |================                |
    3868.238      975     998.9       62    SwPowerCap   |================                |
    3918.380      967     995.5       62    SwPowerCap   |================                |
    3968.722      967     995.5       62    SwPowerCap   |================                |
    4019.164      982     992.6       62    SwPowerCap   |================                |
    4070.243      982     992.6       62    SwPowerCap   |================                |
    4121.249     1035     991.7       62    SwPowerCap   |=================               |
    4172.168     1035     991.7       62    SwPowerCap   |=================               |
    4223.088      967     993.6       63    SwPowerCap   |================                |
    4274.778      967     993.6       63    SwPowerCap   |================                |
    4326.162      967     993.8       63    SwPowerCap   |================                |
    4376.912      967     993.8       63    SwPowerCap   |================                |
    4427.370     1027     993.0       63    SwPowerCap   |=================               |
    4478.287     1027     993.0       63    SwPowerCap   |=================               |
    4531.112     1087     993.7       63    SwPowerCap   |==================              |
    4581.960     1087     993.7       63    SwPowerCap   |==================              |
    4632.266      930     994.2       63    SwPowerCap   |===============                 |
    4683.151      930     994.2       63    SwPowerCap   |===============                 |
    4734.264      990     991.1       62    SwPowerCap   |================                |
    4784.675      990     991.1       62    SwPowerCap   |================                |
    4835.541      982     991.7       63    SwPowerCap   |================                |
    4886.513      982     991.7       63    SwPowerCap   |================                |
    4936.647      885     993.0       63    SwPowerCap   |==============                  |
    4988.559      885     993.0       63    SwPowerCap   |==============                  |
    5040.098     1012     992.4       63    SwPowerCap   |================                |
    5090.995     1012     992.4       63    SwPowerCap   |================                |
    5141.170      997     993.4       63    SwPowerCap   |================                |
    5192.209      997     993.4       63    SwPowerCap   |================                |
    5242.712     1020     990.2       62    SwPowerCap   |=================               |
    5293.471     1020     990.2       62    SwPowerCap   |=================               |
    5344.495      982     990.8       63    SwPowerCap   |================                |
    5395.524      982     990.8       63    SwPowerCap   |================                |
    5446.489      937     991.6       63    SwPowerCap   |===============                 |
    5497.628      937     991.6       63    SwPowerCap   |===============                 |
    5548.092      945     991.3       63    SwPowerCap   |===============                 |
    5598.402      945     991.3       63    SwPowerCap   |===============                 |
    5652.085     1012     982.8       62    SwPowerCap   |================                |
    5702.922     1012     982.8       62    SwPowerCap   |================                |
    5753.895      937     986.1       63    SwPowerCap   |===============                 |
    5804.844      937     986.1       63    SwPowerCap   |===============                 |
    5857.139      855     979.0       62    SwPowerCap   |==============                  |
    5907.556      855     979.0       62    SwPowerCap   |==============                  |
    5957.997      877     982.4       64    SwPowerCap   |==============                  |
    6012.103     1065     982.4       64    SwPowerCap   |=================               |
    6062.319     1065     978.6       63    SwPowerCap   |=================               |
    6114.002      982     980.4       63    SwPowerCap   |================                |
    6165.598      982     980.4       64    SwPowerCap   |================                |
    6215.967      885     982.3       63    SwPowerCap   |==============                  |
    6268.268      885     982.3       63    SwPowerCap   |==============                  |
    6318.436      967     979.8       63    SwPowerCap   |================                |
    6369.243      967     979.8       63    SwPowerCap   |================                |
    6420.380      915     979.5       63    SwPowerCap   |===============                 |
    6472.306      915     979.5       63    SwPowerCap   |===============                 |
    6522.589      885     980.5       64    SwPowerCap   |==============                  |
    6573.525      885     980.5       64    SwPowerCap   |==============                  |
Average Runtime: 7904.06 us
Average Throughput: 1112.86 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5835.488 ms (114 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5764 J (avg 987.8 W over window)
SM Clock: avg 1102.8 MHz sd 132.1 MHz min 862 MHz max 1965 MHz
Power: avg 924.7 W min 225.801 W max 1019.61 W
Temp: avg 42.7 C min 27 C max 45 C
Throttle: SwPowerCap

Trace (114 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.143     1965     225.8       27          none   |================================|
      77.100     1965     225.8       27          none   |================================|
     127.815     1035     321.2       34    SwPowerCap   |=================               |
     178.620     1035     321.2       34    SwPowerCap   |=================               |
     229.405     1170     404.9       36    SwPowerCap   |===================             |
     280.288     1170     404.9       36    SwPowerCap   |===================             |
     331.139     1162     486.0       38    SwPowerCap   |===================             |
     382.019     1162     486.0       38    SwPowerCap   |===================             |
     432.878     1237     558.8       39    SwPowerCap   |====================            |
     483.739     1237     558.8       39    SwPowerCap   |====================            |
     534.565      975     637.3       40    SwPowerCap   |================                |
     585.440      975     637.3       40    SwPowerCap   |================                |
     636.275     1222     714.0       40    SwPowerCap   |====================            |
     687.142     1222     714.0       40    SwPowerCap   |====================            |
     738.118     1102     798.7       41    SwPowerCap   |==================              |
     789.008     1102     798.7       41    SwPowerCap   |==================              |
     839.949     1102     884.2       41    SwPowerCap   |==================              |
     890.812     1102     884.2       41    SwPowerCap   |==================              |
     941.705     1110     958.4       41    SwPowerCap   |==================              |
     992.508     1110     958.4       41    SwPowerCap   |==================              |
    1043.281     1095    1019.6       42    SwPowerCap   |==================              |
    1094.121     1095    1019.6       42    SwPowerCap   |==================              |
    1144.918     1020    1000.5       42    SwPowerCap   |=================               |
    1195.667     1020    1000.5       42    SwPowerCap   |=================               |
    1246.440     1035     999.8       42    SwPowerCap   |=================               |
    1297.348     1035     999.8       42    SwPowerCap   |=================               |
    1348.157     1095     996.8       42    SwPowerCap   |==================              |
    1399.077     1095     996.8       42    SwPowerCap   |==================              |
    1449.922     1095     990.7       42    SwPowerCap   |==================              |
    1501.774     1095     990.7       42    SwPowerCap   |==================              |
    1552.570     1042     996.7       43    SwPowerCap   |=================               |
    1603.462     1042     996.7       43    SwPowerCap   |=================               |
    1654.270     1102    1001.1       42    SwPowerCap   |==================              |
    1705.195     1102    1001.1       42    SwPowerCap   |==================              |
    1762.005     1027     992.0       42    SwPowerCap   |=================               |
    1812.945     1027     992.0       42    SwPowerCap   |=================               |
    1863.592     1102     999.3       43    SwPowerCap   |==================              |
    1914.541     1102     999.3       43    SwPowerCap   |==================              |
    1965.139      997     999.7       43    SwPowerCap   |================                |
    2015.904      997     999.7       43    SwPowerCap   |================                |
    2066.452     1230     990.6       41    SwPowerCap   |====================            |
    2117.199     1230     990.6       41    SwPowerCap   |====================            |
    2167.877     1110     995.0       43    SwPowerCap   |==================              |
    2218.674     1110     995.0       43    SwPowerCap   |==================              |
    2270.412     1057     996.5       43    SwPowerCap   |=================               |
    2321.447     1065     996.5       43    SwPowerCap   |=================               |
    2372.128     1065     998.8       43    SwPowerCap   |=================               |
    2425.136     1035     996.9       43    SwPowerCap   |=================               |
    2475.902     1035     996.9       43    SwPowerCap   |=================               |
    2526.991     1102     994.8       44    SwPowerCap   |==================              |
    2577.772     1102     994.8       44    SwPowerCap   |==================              |
    2628.695     1065     989.8       44    SwPowerCap   |=================               |
    2679.413     1065     989.8       44    SwPowerCap   |=================               |
    2729.459     1095     991.8       43    SwPowerCap   |==================              |
    2780.212     1095     991.8       43    SwPowerCap   |==================              |
    2831.165     1080     989.6       43    SwPowerCap   |==================              |
    2881.913     1080     989.6       43    SwPowerCap   |==================              |
    2932.763     1140     982.5       44    SwPowerCap   |===================             |
    2983.518     1140     982.5       44    SwPowerCap   |===================             |
    3034.379     1147     996.3       44    SwPowerCap   |===================             |
    3085.138     1147     996.3       44    SwPowerCap   |===================             |
    3135.922     1057     993.4       44    SwPowerCap   |=================               |
    3186.755     1057     993.4       44    SwPowerCap   |=================               |
    3237.564     1035     992.3       44    SwPowerCap   |=================               |
    3288.393     1035     992.3       44    SwPowerCap   |=================               |
    3339.231     1155     990.7       44    SwPowerCap   |===================             |
    3390.030     1155     990.7       44    SwPowerCap   |===================             |
    3440.794      967     989.1       44    SwPowerCap   |================                |
    3491.565      967     989.1       44    SwPowerCap   |================                |
    3542.383     1027     988.9       44    SwPowerCap   |=================               |
    3593.238     1027     988.9       44    SwPowerCap   |=================               |
    3644.051     1080     988.6       44    SwPowerCap   |==================              |
    3694.866     1080     988.6       44    SwPowerCap   |==================              |
    3745.777     1125     989.9       44    SwPowerCap   |==================              |
    3796.567     1125     989.9       44    SwPowerCap   |==================              |
    3847.446     1155     988.0       44    SwPowerCap   |===================             |
    3898.228     1155     988.0       44    SwPowerCap   |===================             |
    3950.153      982     991.9       44    SwPowerCap   |================                |
    4001.750      982     991.9       44    SwPowerCap   |================                |
    4054.712     1102     993.4       44    SwPowerCap   |==================              |
    4105.475     1102     993.4       44    SwPowerCap   |==================              |
    4156.244     1140     992.8       44    SwPowerCap   |===================             |
    4207.160     1140     992.8       44    SwPowerCap   |===================             |
    4258.936     1080     991.9       45    SwPowerCap   |==================              |
    4309.743     1080     991.9       45    SwPowerCap   |==================              |
    4360.515     1035     993.8       44    SwPowerCap   |=================               |
    4411.337     1035     993.8       44    SwPowerCap   |=================               |
    4462.158     1095     994.5       44    SwPowerCap   |==================              |
    4512.995     1095     994.5       44    SwPowerCap   |==================              |
    4563.850     1095     996.4       45    SwPowerCap   |==================              |
    4614.639     1095     996.4       45    SwPowerCap   |==================              |
    4665.469     1050     996.8       45    SwPowerCap   |=================               |
    4716.366     1050     996.8       45    SwPowerCap   |=================               |
    4767.135     1102     999.8       45    SwPowerCap   |==================              |
    4817.921     1102     999.8       45    SwPowerCap   |==================              |
    4868.731      862    1000.1       45    SwPowerCap   |==============                  |
    4919.549      862    1000.1       45    SwPowerCap   |==============                  |
    4970.365     1170     991.4       45    SwPowerCap   |===================             |
    5021.101     1170     991.4       45    SwPowerCap   |===================             |
    5072.089     1162     992.0       45    SwPowerCap   |===================             |
    5122.742     1162     992.0       45    SwPowerCap   |===================             |
    5173.505     1087     990.1       45    SwPowerCap   |==================              |
    5224.255     1102     990.1       45    SwPowerCap   |==================              |
    5274.957     1102     990.9       45    SwPowerCap   |==================              |
    5325.737     1095     990.9       45    SwPowerCap   |==================              |
    5376.452     1095     992.8       45    SwPowerCap   |==================              |
    5427.311     1095     993.4       45    SwPowerCap   |==================              |
    5478.256     1095     993.4       45    SwPowerCap   |==================              |
    5529.229     1080     991.8       45    SwPowerCap   |==================              |
    5579.976     1080     991.8       45    SwPowerCap   |==================              |
    5630.950     1095     992.4       45    SwPowerCap   |==================              |
    5682.626     1095     992.4       45    SwPowerCap   |==================              |
    5733.715     1087     989.5       45    SwPowerCap   |==================              |
    5784.386     1087     989.5       45    SwPowerCap   |==================              |
Average Runtime: 7025.46 us
Average Throughput: 1252.03 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5667.240 ms (111 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5650 J (avg 997.0 W over window)
SM Clock: avg 1175.5 MHz sd 130.7 MHz min 997 MHz max 1965 MHz
Power: avg 919.9 W min 206.822 W max 1012.75 W
Temp: avg 44.1 C min 29 C max 46 C
Throttle: SwPowerCap

Trace (111 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.230     1965     206.8       29          none   |================================|
      52.685     1965     206.8       29          none   |================================|
     103.668     1342     289.7       36    SwPowerCap   |======================          |
     154.459     1342     289.7       36    SwPowerCap   |======================          |
     205.489     1087     371.6       38    SwPowerCap   |==================              |
     256.315     1087     371.6       38    SwPowerCap   |==================              |
     307.237     1290     454.4       39    SwPowerCap   |=====================           |
     358.045     1290     454.4       39    SwPowerCap   |=====================           |
     408.865     1290     519.5       41    SwPowerCap   |=====================           |
     459.747     1290     519.5       41    SwPowerCap   |=====================           |
     510.584     1260     621.1       42    SwPowerCap   |=====================           |
     561.486     1260     621.1       42    SwPowerCap   |=====================           |
     612.311     1170     699.8       42    SwPowerCap   |===================             |
     663.249     1170     699.8       42    SwPowerCap   |===================             |
     714.045      997     776.5       42    SwPowerCap   |================                |
     765.004      997     776.5       42    SwPowerCap   |================                |
     815.851     1245     855.5       43    SwPowerCap   |====================            |
     866.852     1245     855.5       43    SwPowerCap   |====================            |
     917.615     1177     928.2       43    SwPowerCap   |===================             |
     968.581     1177     928.2       43    SwPowerCap   |===================             |
    1019.392     1245    1003.2       43    SwPowerCap   |====================            |
    1070.380     1245    1003.2       43    SwPowerCap   |====================            |
    1121.158     1170    1012.7       43    SwPowerCap   |===================             |
    1172.122     1170    1012.7       43    SwPowerCap   |===================             |
    1222.882     1170    1001.6       43    SwPowerCap   |===================             |
    1273.861     1170    1001.6       43    SwPowerCap   |===================             |
    1324.574     1170    1004.5       44    SwPowerCap   |===================             |
    1375.529     1215    1004.5       44    SwPowerCap   |====================            |
    1426.297     1215     996.9       44    SwPowerCap   |====================            |
    1477.294     1162     996.9       44    SwPowerCap   |===================             |
    1532.063     1162     993.7       44    SwPowerCap   |===================             |
    1583.112     1222     995.2       44    SwPowerCap   |====================            |
    1633.763     1222     995.2       44    SwPowerCap   |====================            |
    1684.795     1237     996.7       45    SwPowerCap   |====================            |
    1735.517     1237     996.7       45    SwPowerCap   |====================            |
    1786.502     1260     994.9       44    SwPowerCap   |=====================           |
    1837.227     1260     994.9       44    SwPowerCap   |=====================           |
    1888.200     1095     996.4       45    SwPowerCap   |==================              |
    1938.840     1095     996.4       45    SwPowerCap   |==================              |
    1989.768     1230     993.3       45    SwPowerCap   |====================            |
    2040.479     1230     993.3       45    SwPowerCap   |====================            |
    2092.343     1237     993.3       45    SwPowerCap   |====================            |
    2143.092     1237     993.3       45    SwPowerCap   |====================            |
    2194.107     1095     992.6       45    SwPowerCap   |==================              |
    2252.903     1095     992.6       45    SwPowerCap   |==================              |
    2303.809     1222     990.9       45    SwPowerCap   |====================            |
    2354.444     1222     990.9       45    SwPowerCap   |====================            |
    2405.304     1230     993.0       45    SwPowerCap   |====================            |
    2455.962     1230     993.0       45    SwPowerCap   |====================            |
    2506.803     1095     992.6       45    SwPowerCap   |==================              |
    2557.482     1095     992.6       45    SwPowerCap   |==================              |
    2608.343     1222     993.5       45    SwPowerCap   |====================            |
    2658.948     1222     993.5       45    SwPowerCap   |====================            |
    2709.792     1192     990.1       45    SwPowerCap   |===================             |
    2760.437     1192     990.1       45    SwPowerCap   |===================             |
    2811.416     1147     992.3       45    SwPowerCap   |===================             |
    2862.115     1147     992.3       45    SwPowerCap   |===================             |
    2912.980     1207     989.8       45    SwPowerCap   |====================            |
    2963.641     1207     989.8       45    SwPowerCap   |====================            |
    3014.437     1117     992.2       45    SwPowerCap   |==================              |
    3065.118     1117     992.2       45    SwPowerCap   |==================              |
    3115.887     1230     997.5       46    SwPowerCap   |====================            |
    3166.555     1230     997.5       46    SwPowerCap   |====================            |
    3217.444     1200     995.1       45    SwPowerCap   |====================            |
    3268.068     1200     995.1       45    SwPowerCap   |====================            |
    3318.958     1192     993.7       45    SwPowerCap   |===================             |
    3369.630     1192     993.7       45    SwPowerCap   |===================             |
    3420.407     1215     992.6       45    SwPowerCap   |====================            |
    3471.062     1215     992.6       45    SwPowerCap   |====================            |
    3523.021     1117     995.4       45    SwPowerCap   |==================              |
    3574.734     1117     995.4       45    SwPowerCap   |==================              |
    3625.771     1095     996.1       45    SwPowerCap   |==================              |
    3676.455     1020     996.1       45    SwPowerCap   |=================               |
    3731.465     1020     995.9       45    SwPowerCap   |=================               |
    3782.545     1095     997.1       45    SwPowerCap   |==================              |
    3833.305     1095     997.1       45    SwPowerCap   |==================              |
    3884.301     1192    1001.8       46    SwPowerCap   |===================             |
    3935.099     1192    1001.8       46    SwPowerCap   |===================             |
    3986.085     1200    1000.3       45    SwPowerCap   |====================            |
    4036.827     1200    1000.3       45    SwPowerCap   |====================            |
    4090.724     1147     998.2       46    SwPowerCap   |===================             |
    4141.450     1147     998.2       46    SwPowerCap   |===================             |
    4192.420     1125     996.4       46    SwPowerCap   |==================              |
    4243.142     1125     996.4       46    SwPowerCap   |==================              |
    4294.089     1125     999.3       46    SwPowerCap   |==================              |
    4344.684     1125     999.3       46    SwPowerCap   |==================              |
    4395.587     1087    1001.6       46    SwPowerCap   |==================              |
    4446.340     1087    1001.6       46    SwPowerCap   |==================              |
    4497.305     1095     999.9       46    SwPowerCap   |==================              |
    4548.043     1095     999.9       46    SwPowerCap   |==================              |
    4598.986     1102     998.4       46    SwPowerCap   |==================              |
    4649.753     1102     998.4       46    SwPowerCap   |==================              |
    4700.756     1095     998.4       46    SwPowerCap   |==================              |
    4751.397     1095     998.4       46    SwPowerCap   |==================              |
    4802.457     1132     998.9       46    SwPowerCap   |==================              |
    4853.201     1132     998.9       46    SwPowerCap   |==================              |
    4904.229     1080     999.4       46    SwPowerCap   |==================              |
    4954.927     1080     999.4       46    SwPowerCap   |==================              |
    5005.849     1012     995.3       45    SwPowerCap   |================                |
    5056.588     1012     995.3       45    SwPowerCap   |================                |
    5107.492     1080     991.8       46    SwPowerCap   |==================              |
    5158.235     1080     991.8       46    SwPowerCap   |==================              |
    5209.167     1162     995.0       46    SwPowerCap   |===================             |
    5259.891     1162     995.0       46    SwPowerCap   |===================             |
    5310.862     1177     998.1       46    SwPowerCap   |===================             |
    5361.588     1177     998.1       46    SwPowerCap   |===================             |
    5412.480     1027     993.2       46    SwPowerCap   |=================               |
    5464.232     1027     993.2       46    SwPowerCap   |=================               |
    5515.103     1080     993.5       46    SwPowerCap   |==================              |
    5565.754     1080     993.5       46    SwPowerCap   |==================              |
    5616.602     1057     988.3       46    SwPowerCap   |=================               |
Average Runtime: 6893.15 us
Average Throughput: 1276.06 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5878.654 ms (110 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5878 J (avg 1000.0 W over window)
SM Clock: avg 1093.0 MHz sd 146.3 MHz min 907 MHz max 1965 MHz
Power: avg 919.7 W min 211.212 W max 1034.03 W
Temp: avg 53.6 C min 38 C max 56 C
Throttle: SwPowerCap

Trace (110 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.149     1965     211.2       38          none   |================================|
      51.018     1965     211.2       38          none   |================================|
     101.838     1477     275.8       38          none   |========================        |
     156.518     1477     275.8       38          none   |========================        |
     211.479     1365     383.4       48    SwPowerCap   |======================          |
     262.319     1365     383.4       48    SwPowerCap   |======================          |
     318.226     1080     462.5       50    SwPowerCap   |==================              |
     370.255     1080     462.5       50    SwPowerCap   |==================              |
     421.040     1162     547.4       50    SwPowerCap   |===================             |
     471.999     1162     547.4       50    SwPowerCap   |===================             |
     522.881     1140     628.6       51    SwPowerCap   |===================             |
     573.833     1140     628.6       51    SwPowerCap   |===================             |
     624.663     1125     709.9       52    SwPowerCap   |==================              |
     675.614     1125     709.9       52    SwPowerCap   |==================              |
     726.398     1042     788.3       52    SwPowerCap   |=================               |
     776.577      997     788.3       52    SwPowerCap   |================                |
     827.361      997     864.8       52    SwPowerCap   |================                |
     878.246     1117     864.8       52    SwPowerCap   |==================              |
     929.187     1117     934.6       52    SwPowerCap   |==================              |
    1073.294     1132    1008.5       53    SwPowerCap   |==================              |
    1124.298     1102    1034.0       53    SwPowerCap   |==================              |
    1175.292     1102    1034.0       53    SwPowerCap   |==================              |
    1226.067      975    1016.3       53    SwPowerCap   |================                |
    1276.163      975    1016.3       53    SwPowerCap   |================                |
    1326.936      990    1001.9       53    SwPowerCap   |================                |
    1377.030      982    1001.9       53    SwPowerCap   |================                |
    1427.950      982     997.0       53    SwPowerCap   |================                |
    1478.029     1095     997.0       53    SwPowerCap   |==================              |
    1528.939     1095     992.0       53    SwPowerCap   |==================              |
    1579.017     1027     992.0       53    SwPowerCap   |=================               |
    1629.827     1027     992.9       54    SwPowerCap   |=================               |
    1680.875     1057     990.5       54    SwPowerCap   |=================               |
    1731.675     1057     990.5       53    SwPowerCap   |=================               |
    1781.754     1087     993.2       54    SwPowerCap   |==================              |
    1861.023     1087     993.2       54    SwPowerCap   |==================              |
    1911.908     1027     996.2       54    SwPowerCap   |=================               |
    1962.708     1027     996.2       54    SwPowerCap   |=================               |
    2013.731      982     994.1       54    SwPowerCap   |================                |
    2064.563      982     994.1       54    SwPowerCap   |================                |
    2115.634     1095     986.6       54    SwPowerCap   |==================              |
    2166.383     1095     986.6       54    SwPowerCap   |==================              |
    2217.368      907     988.7       54    SwPowerCap   |===============                 |
    2268.130      907     988.7       54    SwPowerCap   |===============                 |
    2325.207      907     978.4       53    SwPowerCap   |===============                 |
    2378.219     1095     978.4       53    SwPowerCap   |==================              |
    2428.931     1095     977.7       52    SwPowerCap   |==================              |
    2480.036     1080     977.7       52    SwPowerCap   |==================              |
    2531.900     1080     981.8       54    SwPowerCap   |==================              |
    2583.106     1102     981.1       54    SwPowerCap   |==================              |
    2633.992     1102     981.1       54    SwPowerCap   |==================              |
    2685.064     1110     983.5       55    SwPowerCap   |==================              |
    2735.941     1110     983.5       55    SwPowerCap   |==================              |
    2786.160     1080     985.0       55    SwPowerCap   |==================              |
    2837.049     1080     985.0       55    SwPowerCap   |==================              |
    2888.016     1102     983.2       54    SwPowerCap   |==================              |
    2938.856     1102     983.2       54    SwPowerCap   |==================              |
    2990.803     1087     985.1       55    SwPowerCap   |==================              |
    3041.686     1087     985.1       55    SwPowerCap   |==================              |
    3092.731     1087     986.6       54    SwPowerCap   |==================              |
    3143.664     1087     986.6       54    SwPowerCap   |==================              |
    3194.738     1170     984.4       55    SwPowerCap   |===================             |
    3245.577     1170     984.4       55    SwPowerCap   |===================             |
    3295.628     1095     995.9       55    SwPowerCap   |==================              |
    3346.511     1095     995.9       55    SwPowerCap   |==================              |
    3397.528     1020    1001.3       55    SwPowerCap   |=================               |
    3448.459     1020    1001.3       55    SwPowerCap   |=================               |
    3499.477     1065     999.4       55    SwPowerCap   |=================               |
    3550.441     1065     999.4       55    SwPowerCap   |=================               |
    3601.432     1095     998.5       55    SwPowerCap   |==================              |
    3652.170     1095     998.5       55    SwPowerCap   |==================              |
    3703.109     1110     995.4       55    SwPowerCap   |==================              |
    3754.145     1110     995.4       55    SwPowerCap   |==================              |
    3805.145     1065     994.3       55    SwPowerCap   |=================               |
    3856.015     1065     994.3       55    SwPowerCap   |=================               |
    3906.995     1065     996.3       55    SwPowerCap   |=================               |
    3957.709     1065     996.3       55    SwPowerCap   |=================               |
    4008.586     1042     996.2       55    SwPowerCap   |=================               |
    4059.395     1042     996.2       55    SwPowerCap   |=================               |
    4110.351     1072     998.1       55    SwPowerCap   |=================               |
    4163.096     1072     998.1       55    SwPowerCap   |=================               |
    4218.176     1027     998.7       56    SwPowerCap   |=================               |
    4271.927     1027     998.7       56    SwPowerCap   |=================               |
    4322.941     1072     996.9       56    SwPowerCap   |=================               |
    4373.744     1072     996.9       56    SwPowerCap   |=================               |
    4425.738     1110     994.9       56    SwPowerCap   |==================              |
    4476.531     1110     994.9       56    SwPowerCap   |==================              |
    4527.452     1005    1000.2       56    SwPowerCap   |================                |
    4651.347     1057     999.2       55    SwPowerCap   |=================               |
    4703.354     1020    1000.3       56    SwPowerCap   |=================               |
    4802.772     1027     998.7       56    SwPowerCap   |=================               |
    4854.490     1027     998.7       56    SwPowerCap   |=================               |
    4909.350     1072     997.3       56    SwPowerCap   |=================               |
    4960.104     1072     997.3       56    SwPowerCap   |=================               |
    5012.997     1035     996.3       56    SwPowerCap   |=================               |
    5065.859     1035     996.3       56    SwPowerCap   |=================               |
    5116.860     1012     996.4       56    SwPowerCap   |================                |
    5167.660     1012     996.4       56    SwPowerCap   |================                |
    5218.704      982     992.6       56    SwPowerCap   |================                |
    5269.552      982     992.6       56    SwPowerCap   |================                |
    5319.610     1140     996.7       56    SwPowerCap   |===================             |
    5370.465     1140     996.7       56    SwPowerCap   |===================             |
    5421.575     1005     996.5       56    SwPowerCap   |================                |
    5472.397     1005     996.5       56    SwPowerCap   |================                |
    5522.553     1057     992.1       56    SwPowerCap   |=================               |
    5573.436     1057     992.1       56    SwPowerCap   |=================               |
    5623.510     1057     994.2       56    SwPowerCap   |=================               |
    5674.364     1057     994.2       56    SwPowerCap   |=================               |
    5725.445     1080     994.1       56    SwPowerCap   |==================              |
    5775.520     1080     994.1       56    SwPowerCap   |==================              |
    5826.534     1110     995.1       56    SwPowerCap   |==================              |
Average Runtime: 7088.27 us
Average Throughput: 1240.94 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5571.341 ms (109 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5555 J (avg 997.2 W over window)
SM Clock: avg 1195.3 MHz sd 135.0 MHz min 1095 MHz max 1965 MHz
Power: avg 919.0 W min 205.155 W max 1024.73 W
Temp: avg 50.8 C min 35 C max 53 C
Throttle: SwPowerCap

Trace (109 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.163     1965     205.2       35          none   |================================|
      51.620     1965     230.4       35          none   |================================|
     102.655     1965     230.4       35          none   |================================|
     153.597     1305     338.6       46    SwPowerCap   |=====================           |
     209.593     1305     338.6       46    SwPowerCap   |=====================           |
     261.622     1155     415.2       46    SwPowerCap   |===================             |
     312.450     1155     415.2       46    SwPowerCap   |===================             |
     363.388     1260     497.9       47    SwPowerCap   |=====================           |
     414.179     1260     497.9       47    SwPowerCap   |=====================           |
     465.136     1260     583.7       48    SwPowerCap   |=====================           |
     515.939     1260     583.7       48    SwPowerCap   |=====================           |
     566.963     1095     661.4       48    SwPowerCap   |==================              |
     617.758     1095     661.4       48    SwPowerCap   |==================              |
     667.834     1132     740.8       49    SwPowerCap   |==================              |
     718.588     1132     740.8       49    SwPowerCap   |==================              |
     769.601     1162     821.1       49    SwPowerCap   |===================             |
     821.407     1162     821.1       49    SwPowerCap   |===================             |
     872.512     1162     909.1       49    SwPowerCap   |===================             |
     923.309     1162     909.1       49    SwPowerCap   |===================             |
     973.398     1215     967.9       50    SwPowerCap   |====================            |
    1024.144     1215     967.9       50    SwPowerCap   |====================            |
    1074.274     1230    1024.7       50    SwPowerCap   |====================            |
    1124.945     1230    1024.7       50    SwPowerCap   |====================            |
    1175.901     1252     998.5       50    SwPowerCap   |====================            |
    1226.637     1252     998.5       50    SwPowerCap   |====================            |
    1277.487     1170    1001.3       51    SwPowerCap   |===================             |
    1328.182     1170    1001.3       51    SwPowerCap   |===================             |
    1379.103     1162    1000.2       51    SwPowerCap   |===================             |
    1429.850     1162    1000.2       51    SwPowerCap   |===================             |
    1480.708     1162     996.0       51    SwPowerCap   |===================             |
    1531.546     1162     996.0       51    SwPowerCap   |===================             |
    1582.470     1170     995.7       51    SwPowerCap   |===================             |
    1633.327     1170     995.7       51    SwPowerCap   |===================             |
    1684.196     1170     996.4       51    SwPowerCap   |===================             |
    1735.004     1170     996.4       51    SwPowerCap   |===================             |
    1785.853     1170     996.3       51    SwPowerCap   |===================             |
    1836.722     1170     996.3       51    SwPowerCap   |===================             |
    1887.601     1200     997.4       51    SwPowerCap   |====================            |
    1938.466     1200     997.4       51    SwPowerCap   |====================            |
    1989.357     1162     997.9       51    SwPowerCap   |===================             |
    2040.182     1102     997.9       51    SwPowerCap   |==================              |
    2091.179     1102     995.4       51    SwPowerCap   |==================              |
    2142.026     1102     995.4       51    SwPowerCap   |==================              |
    2192.806     1102     994.9       51    SwPowerCap   |==================              |
    2243.584     1155     993.5       51    SwPowerCap   |===================             |
    2294.342     1155     993.5       51    SwPowerCap   |===================             |
    2349.253     1200     992.4       51    SwPowerCap   |====================            |
    2400.178     1200     992.4       51    SwPowerCap   |====================            |
    2451.065     1192     993.4       51    SwPowerCap   |===================             |
    2502.056     1192     993.4       51    SwPowerCap   |===================             |
    2552.993     1162     994.1       52    SwPowerCap   |===================             |
    2604.083     1162     994.1       52    SwPowerCap   |===================             |
    2655.023     1200     994.0       52    SwPowerCap   |====================            |
    2706.018     1200     994.0       52    SwPowerCap   |====================            |
    2757.079     1162     994.6       52    SwPowerCap   |===================             |
    2808.068     1162     994.6       52    SwPowerCap   |===================             |
    2859.040     1170     992.5       52    SwPowerCap   |===================             |
    2910.084     1170     992.5       52    SwPowerCap   |===================             |
    2961.131     1162     992.3       52    SwPowerCap   |===================             |
    3012.185     1162     992.3       52    SwPowerCap   |===================             |
    3062.286     1200     993.1       52    SwPowerCap   |====================            |
    3113.252     1200     993.1       52    SwPowerCap   |====================            |
    3164.313     1170     994.1       52    SwPowerCap   |===================             |
    3215.255     1170     994.1       52    SwPowerCap   |===================             |
    3266.281     1162     994.7       52    SwPowerCap   |===================             |
    3317.301     1162     994.7       52    SwPowerCap   |===================             |
    3368.300     1170     995.2       52    SwPowerCap   |===================             |
    3419.326     1170     995.2       52    SwPowerCap   |===================             |
    3470.240     1222     991.6       52    SwPowerCap   |====================            |
    3521.242     1222     991.6       52    SwPowerCap   |====================            |
    3572.187     1162     991.9       52    SwPowerCap   |===================             |
    3623.250     1162     991.9       52    SwPowerCap   |===================             |
    3674.237     1200     991.5       52    SwPowerCap   |====================            |
    3725.179     1200     991.5       52    SwPowerCap   |====================            |
    3776.185     1155     990.8       52    SwPowerCap   |===================             |
    3827.274     1155     990.8       52    SwPowerCap   |===================             |
    3878.259     1162     992.2       52    SwPowerCap   |===================             |
    3929.250     1162     992.2       52    SwPowerCap   |===================             |
    3980.325     1162     991.6       52    SwPowerCap   |===================             |
    4031.333     1162     991.6       52    SwPowerCap   |===================             |
    4082.446     1147     991.7       52    SwPowerCap   |===================             |
    4136.312     1147     991.7       52    SwPowerCap   |===================             |
    4188.238     1162     991.6       52    SwPowerCap   |===================             |
    4239.118     1162     991.6       52    SwPowerCap   |===================             |
    4290.036     1192     991.4       53    SwPowerCap   |===================             |
    4343.932     1185     991.4       53    SwPowerCap   |===================             |
    4394.730     1185     992.2       53    SwPowerCap   |===================             |
    4445.430     1170     994.6       53    SwPowerCap   |===================             |
    4496.345     1170     994.6       53    SwPowerCap   |===================             |
    4547.097     1162     995.6       53    SwPowerCap   |===================             |
    4598.155     1162     995.6       53    SwPowerCap   |===================             |
    4648.900     1162     998.5       53    SwPowerCap   |===================             |
    4699.923     1162     998.5       53    SwPowerCap   |===================             |
    4750.631     1162     998.6       53    SwPowerCap   |===================             |
    4801.632     1162     998.6       53    SwPowerCap   |===================             |
    4852.354     1140     998.0       53    SwPowerCap   |===================             |
    4903.394     1140     998.0       53    SwPowerCap   |===================             |
    4954.101     1140     998.0       53    SwPowerCap   |===================             |
    5005.041     1140     998.0       53    SwPowerCap   |===================             |
    5055.946     1147     998.0       53    SwPowerCap   |===================             |
    5106.879     1147     998.0       53    SwPowerCap   |===================             |
    5163.873     1207     998.1       53    SwPowerCap   |====================            |
    5214.708     1207     998.1       53    SwPowerCap   |====================            |
    5265.611     1140     998.5       53    SwPowerCap   |===================             |
    5316.626     1140     998.5       53    SwPowerCap   |===================             |
    5367.488     1162     998.1       53    SwPowerCap   |===================             |
    5418.437     1162     998.1       53    SwPowerCap   |===================             |
    5469.305     1132     998.2       53    SwPowerCap   |==================              |
    5520.311     1132     998.2       53    SwPowerCap   |==================              |
Average Runtime: 6693.2 us
Average Throughput: 1314.18 TFLOP/s
```

</details>

### 32768x32768x32768

<details>
<summary>10 runs</summary>

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 5454.921 ms (107 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5449 J (avg 998.9 W over window)
SM Clock: avg 953.8 MHz sd 188.5 MHz min 810 MHz max 1965 MHz
Power: avg 917.7 W min 199.906 W max 1036.74 W
Temp: avg 45.4 C min 31 C max 48 C
Throttle: SwPowerCap

Trace (107 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.196     1965     199.9       31          none   |================================|
      51.634     1965     208.9       32          none   |================================|
     103.417     1965     208.9       32          none   |================================|
     154.294     1282     315.8       40          none   |=====================           |
     211.213     1282     315.8       40          none   |=====================           |
     263.252     1282     422.9       43    SwPowerCap   |=====================           |
     314.039     1035     422.9       43    SwPowerCap   |=================               |
     365.080     1035     499.2       41    SwPowerCap   |=================               |
     415.809      885     499.2       41    SwPowerCap   |==============                  |
     466.804      885     588.0       42    SwPowerCap   |==============                  |
     517.485      832     659.6       42    SwPowerCap   |==============                  |
     568.433      832     659.6       42    SwPowerCap   |==============                  |
     619.211      855     734.9       43    SwPowerCap   |==============                  |
     670.132      855     734.9       43    SwPowerCap   |==============                  |
     720.904      930     816.5       44    SwPowerCap   |===============                 |
     771.805      930     816.5       44    SwPowerCap   |===============                 |
     822.556      922     892.1       44    SwPowerCap   |===============                 |
     873.562      922     892.1       44    SwPowerCap   |===============                 |
     924.288      870     966.3       44    SwPowerCap   |==============                  |
     975.334      870     966.3       44    SwPowerCap   |==============                  |
    1026.097      937    1036.7       45    SwPowerCap   |===============                 |
    1077.024      937    1036.7       45    SwPowerCap   |===============                 |
    1127.798      945    1015.5       45    SwPowerCap   |===============                 |
    1178.939      945    1015.5       45    SwPowerCap   |===============                 |
    1230.591      967     990.1       44    SwPowerCap   |================                |
    1281.618      967     990.1       44    SwPowerCap   |================                |
    1332.398      982     995.3       45    SwPowerCap   |================                |
    1382.441      982     995.3       45    SwPowerCap   |================                |
    1433.134      877     983.2       45    SwPowerCap   |==============                  |
    1484.256      877     983.2       45    SwPowerCap   |==============                  |
    1535.123      892     987.6       45    SwPowerCap   |===============                 |
    1586.124      892     987.6       45    SwPowerCap   |===============                 |
    1637.059      930     990.4       45    SwPowerCap   |===============                 |
    1688.128      930     990.4       45    SwPowerCap   |===============                 |
    1738.903      892     993.0       45    SwPowerCap   |===============                 |
    1789.984      892     993.0       45    SwPowerCap   |===============                 |
    1840.938      915     989.9       46    SwPowerCap   |===============                 |
    1891.996      915     989.9       46    SwPowerCap   |===============                 |
    1943.804      967     995.2       46    SwPowerCap   |================                |
    1993.929      967     995.2       46    SwPowerCap   |================                |
    2044.648      847     997.0       46    SwPowerCap   |==============                  |
    2095.739      847     997.0       46    SwPowerCap   |==============                  |
    2146.512      885     993.0       46    SwPowerCap   |==============                  |
    2199.491      885     993.0       46    SwPowerCap   |==============                  |
    2251.188      885     992.1       46    SwPowerCap   |==============                  |
    2302.067      885     992.1       46    SwPowerCap   |==============                  |
    2352.692      915     987.1       46    SwPowerCap   |===============                 |
    2403.526      915     987.1       46    SwPowerCap   |===============                 |
    2454.191      907     989.1       46    SwPowerCap   |===============                 |
    2505.024      907     989.1       46    SwPowerCap   |===============                 |
    2555.621      877     993.1       46    SwPowerCap   |==============                  |
    2606.344      877     993.1       46    SwPowerCap   |==============                  |
    2657.009      877     994.5       46    SwPowerCap   |==============                  |
    2707.798      877     994.5       46    SwPowerCap   |==============                  |
    2758.517      945     992.2       46    SwPowerCap   |===============                 |
    2809.373      945     992.2       46    SwPowerCap   |===============                 |
    2860.032      870     997.2       46    SwPowerCap   |==============                  |
    2910.915      870     997.2       46    SwPowerCap   |==============                  |
    2961.511      960     985.5       46    SwPowerCap   |================                |
    3011.705      960     985.5       46    SwPowerCap   |================                |
    3062.350      810     994.3       48    SwPowerCap   |=============                   |
    3113.178      810     994.3       48    SwPowerCap   |=============                   |
    3163.764      990     989.6       46    SwPowerCap   |================                |
    3214.523      990     989.6       46    SwPowerCap   |================                |
    3265.129      967     992.1       46    SwPowerCap   |================                |
    3316.007      862     992.1       46    SwPowerCap   |==============                  |
    3366.599      862     997.0       47    SwPowerCap   |==============                  |
    3417.361      945     997.0       47    SwPowerCap   |===============                 |
    3468.097      945     988.3       46    SwPowerCap   |===============                 |
    3518.797      960     990.9       46    SwPowerCap   |================                |
    3569.365      960     990.9       47    SwPowerCap   |================                |
    3620.205      975     987.6       47    SwPowerCap   |================                |
    3670.878      975     987.6       47    SwPowerCap   |================                |
    3721.492      832     992.7       47    SwPowerCap   |==============                  |
    3772.126      832     992.7       47    SwPowerCap   |==============                  |
    3822.826      915     985.2       47    SwPowerCap   |===============                 |
    3873.543      915     985.2       47    SwPowerCap   |===============                 |
    3924.275      960     995.0       48    SwPowerCap   |================                |
    3974.970      960     995.0       48    SwPowerCap   |================                |
    4025.683      975     986.6       46    SwPowerCap   |================                |
    4076.452      975     986.6       46    SwPowerCap   |================                |
    4127.182      930     991.2       47    SwPowerCap   |===============                 |
    4177.906      930     991.2       47    SwPowerCap   |===============                 |
    4228.624      960     990.0       47    SwPowerCap   |================                |
    4279.347      960     990.0       47    SwPowerCap   |================                |
    4330.069      930     987.3       47    SwPowerCap   |===============                 |
    4380.847      930     987.3       47    SwPowerCap   |===============                 |
    4431.543      952     996.4       48    SwPowerCap   |================                |
    4482.396      952     996.4       48    SwPowerCap   |================                |
    4533.047      832     992.5       48    SwPowerCap   |==============                  |
    4583.795      832     992.5       48    SwPowerCap   |==============                  |
    4634.432      937     991.9       47    SwPowerCap   |===============                 |
    4685.134      937     991.9       47    SwPowerCap   |===============                 |
    4735.732      862     988.7       47    SwPowerCap   |==============                  |
    4786.438      862     988.7       47    SwPowerCap   |==============                  |
    4837.069      952     993.9       47    SwPowerCap   |================                |
    4887.868      952     993.9       47    SwPowerCap   |================                |
    4938.512      945     989.0       48    SwPowerCap   |===============                 |
    4989.421      945     989.0       48    SwPowerCap   |===============                 |
    5040.038      832     989.9       47    SwPowerCap   |==============                  |
    5090.856      832     989.9       47    SwPowerCap   |==============                  |
    5149.608      840     992.5       48    SwPowerCap   |==============                  |
    5200.503      840     992.5       48    SwPowerCap   |==============                  |
    5251.209      945     990.7       47    SwPowerCap   |===============                 |
    5302.267      945     990.7       47    SwPowerCap   |===============                 |
    5353.042      930     991.3       48    SwPowerCap   |===============                 |
    5403.882      930     991.3       48    SwPowerCap   |===============                 |
Average Runtime: 66722 us
Average Throughput: 1054.66 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 5447.997 ms (107 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5341 J (avg 980.5 W over window)
SM Clock: avg 926.7 MHz sd 169.8 MHz min 750 MHz max 1965 MHz
Power: avg 912.7 W min 240.436 W max 1005.09 W
Temp: avg 55.4 C min 42 C max 58 C
Throttle: SwPowerCap

Trace (107 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.212     1965     240.4       42          none   |================================|
      51.978     1965     240.4       42          none   |================================|
     102.709     1447     304.4       49          none   |========================        |
     153.658     1447     304.4       49          none   |========================        |
     204.398      967     386.8       49    SwPowerCap   |================                |
     255.422      967     386.8       49    SwPowerCap   |================                |
     306.108      982     494.7       51    SwPowerCap   |================                |
     357.023      982     494.7       51    SwPowerCap   |================                |
     407.766      945     554.2       53    SwPowerCap   |===============                 |
     458.786      945     554.2       53    SwPowerCap   |===============                 |
     509.410      967     624.7       53    SwPowerCap   |================                |
     560.482      967     624.7       53    SwPowerCap   |================                |
     611.330      997     718.3       54    SwPowerCap   |================                |
     662.358      997     718.3       54    SwPowerCap   |================                |
     713.201      750     766.4       53    SwPowerCap   |============                    |
     764.195      750     766.4       53    SwPowerCap   |============                    |
     814.960      772     845.1       55    SwPowerCap   |=============                   |
     865.924      772     845.1       55    SwPowerCap   |=============                   |
     916.787      967     914.8       54    SwPowerCap   |================                |
     967.786      967     914.8       54    SwPowerCap   |================                |
    1018.716      862     986.8       55    SwPowerCap   |==============                  |
    1069.676      862     986.8       55    SwPowerCap   |==============                  |
    1120.656      952    1005.1       55    SwPowerCap   |================                |
    1171.552      952    1005.1       55    SwPowerCap   |================                |
    1222.584      840     999.6       55    SwPowerCap   |==============                  |
    1273.519      840     999.6       55    SwPowerCap   |==============                  |
    1324.542      870     995.8       55    SwPowerCap   |==============                  |
    1375.486      885     995.8       55    SwPowerCap   |==============                  |
    1427.320      885     987.0       56    SwPowerCap   |==============                  |
    1479.182      922     987.8       56    SwPowerCap   |===============                 |
    1533.071      922     987.8       55    SwPowerCap   |===============                 |
    1583.916      900     979.6       55    SwPowerCap   |===============                 |
    1634.702      900     979.6       55    SwPowerCap   |===============                 |
    1685.549      922     990.6       55    SwPowerCap   |===============                 |
    1736.512      922     990.6       55    SwPowerCap   |===============                 |
    1787.533      885     984.5       56    SwPowerCap   |==============                  |
    1838.399      885     984.5       56    SwPowerCap   |==============                  |
    1889.303      847     986.6       56    SwPowerCap   |==============                  |
    1940.186      847     986.6       56    SwPowerCap   |==============                  |
    1991.209      952     988.9       56    SwPowerCap   |================                |
    2042.033      952     988.9       56    SwPowerCap   |================                |
    2092.908      900     986.4       56    SwPowerCap   |===============                 |
    2143.821      900     986.4       56    SwPowerCap   |===============                 |
    2194.729      945     989.0       56    SwPowerCap   |===============                 |
    2244.931      945     989.0       56    SwPowerCap   |===============                 |
    2295.757      847     988.3       56    SwPowerCap   |==============                  |
    2346.738      847     988.3       56    SwPowerCap   |==============                  |
    2397.627      862     986.5       56    SwPowerCap   |==============                  |
    2448.551      862     986.5       56    SwPowerCap   |==============                  |
    2499.506      855     984.1       56    SwPowerCap   |==============                  |
    2550.524      855     984.1       56    SwPowerCap   |==============                  |
    2600.592      960     985.2       56    SwPowerCap   |================                |
    2651.550      960     985.2       56    SwPowerCap   |================                |
    2701.598      832     985.2       56    SwPowerCap   |==============                  |
    2752.590      832     985.2       56    SwPowerCap   |==============                  |
    2803.646      952     984.1       56    SwPowerCap   |================                |
    2854.582      952     984.1       56    SwPowerCap   |================                |
    2905.601      862     983.4       56    SwPowerCap   |==============                  |
    2956.528      862     983.4       56    SwPowerCap   |==============                  |
    3007.405      915     985.3       56    SwPowerCap   |===============                 |
    3058.299      915     985.3       56    SwPowerCap   |===============                 |
    3109.399      885     984.6       57    SwPowerCap   |==============                  |
    3160.333      885     984.6       57    SwPowerCap   |==============                  |
    3211.170      952     984.6       56    SwPowerCap   |================                |
    3261.321      952     984.6       56    SwPowerCap   |================                |
    3312.053      877     985.0       57    SwPowerCap   |==============                  |
    3362.934      877     985.0       57    SwPowerCap   |==============                  |
    3414.778      900     991.6       57    SwPowerCap   |===============                 |
    3465.866      900     991.6       57    SwPowerCap   |===============                 |
    3516.876      847     990.4       57    SwPowerCap   |==============                  |
    3567.917      847     990.4       57    SwPowerCap   |==============                  |
    3619.003      937     992.0       56    SwPowerCap   |===============                 |
    3669.984      937     992.0       56    SwPowerCap   |===============                 |
    3721.006      817     988.9       57    SwPowerCap   |=============                   |
    3772.026      817     988.9       57    SwPowerCap   |=============                   |
    3823.039      885     993.2       56    SwPowerCap   |==============                  |
    3873.977      885     993.2       56    SwPowerCap   |==============                  |
    3924.851      877     990.8       57    SwPowerCap   |==============                  |
    3975.883      877     990.8       57    SwPowerCap   |==============                  |
    4026.775      870     992.1       57    SwPowerCap   |==============                  |
    4076.852      847     992.1       57    SwPowerCap   |==============                  |
    4127.715      847     989.3       57    SwPowerCap   |==============                  |
    4178.762      952     989.3       57    SwPowerCap   |================                |
    4229.809      952     990.1       56    SwPowerCap   |================                |
    4280.718      832     990.1       56    SwPowerCap   |==============                  |
    4331.500      832     986.6       57    SwPowerCap   |==============                  |
    4381.587      870     984.2       57    SwPowerCap   |==============                  |
    4432.358      870     984.2       57    SwPowerCap   |==============                  |
    4482.403      885     985.7       57    SwPowerCap   |==============                  |
    4533.083      885     985.7       57    SwPowerCap   |==============                  |
    4584.189      937     984.8       57    SwPowerCap   |===============                 |
    4634.818      937     984.8       57    SwPowerCap   |===============                 |
    4685.850      937     986.9       57    SwPowerCap   |===============                 |
    4736.644      937     986.9       57    SwPowerCap   |===============                 |
    4787.588      885     983.8       57    SwPowerCap   |==============                  |
    4838.343      885     983.8       57    SwPowerCap   |==============                  |
    4889.364      930     986.5       57    SwPowerCap   |===============                 |
    4940.150      930     986.5       57    SwPowerCap   |===============                 |
    4991.138      832     987.5       58    SwPowerCap   |==============                  |
    5041.788      832     987.5       58    SwPowerCap   |==============                  |
    5092.856      877     988.7       57    SwPowerCap   |==============                  |
    5143.430      877     988.7       57    SwPowerCap   |==============                  |
    5194.241      877     988.0       57    SwPowerCap   |==============                  |
    5244.946      877     988.0       57    SwPowerCap   |==============                  |
    5295.689      960     989.9       57    SwPowerCap   |================                |
    5346.402      960     989.9       57    SwPowerCap   |================                |
    5397.329      907     988.7       58    SwPowerCap   |===============                 |
Average Runtime: 65574.1 us
Average Throughput: 1073.12 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 5528.213 ms (108 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5493 J (avg 993.8 W over window)
SM Clock: avg 941.7 MHz sd 184.8 MHz min 765 MHz max 1965 MHz
Power: avg 914.7 W min 208.508 W max 1007.33 W
Temp: avg 49.6 C min 36 C max 52 C
Throttle: SwPowerCap

Trace (108 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.164     1965     208.5       36          none   |================================|
      51.507     1965     249.5       36          none   |================================|
     102.278     1965     249.5       36          none   |================================|
     153.273      832     329.5       44    SwPowerCap   |==============                  |
     204.079      832     329.5       44    SwPowerCap   |==============                  |
     255.073      990     410.1       44    SwPowerCap   |================                |
     305.907      990     410.1       44    SwPowerCap   |================                |
     357.104     1050     518.1       46    SwPowerCap   |=================               |
     407.851     1050     518.1       46    SwPowerCap   |=================               |
     458.853      877     590.6       46    SwPowerCap   |==============                  |
     509.582      877     590.6       46    SwPowerCap   |==============                  |
     560.535      952     662.2       48    SwPowerCap   |================                |
     611.266      952     662.2       48    SwPowerCap   |================                |
     662.344      960     751.1       47    SwPowerCap   |================                |
     713.142      960     751.1       47    SwPowerCap   |================                |
     764.073      765     831.6       48    SwPowerCap   |============                    |
     814.821      765     831.6       48    SwPowerCap   |============                    |
     871.004     1087     897.5       47    SwPowerCap   |==================              |
     923.727     1087     897.5       47    SwPowerCap   |==================              |
     974.838      772     972.7       49    SwPowerCap   |=============                   |
    1026.587      772     972.7       49    SwPowerCap   |=============                   |
    1077.650      772    1007.3       48    SwPowerCap   |=============                   |
    1128.410      772    1007.3       48    SwPowerCap   |=============                   |
    1179.379      877     996.0       49    SwPowerCap   |==============                  |
    1230.140      877     996.0       49    SwPowerCap   |==============                  |
    1281.139      810     991.7       48    SwPowerCap   |=============                   |
    1331.921      810     991.7       48    SwPowerCap   |=============                   |
    1385.021      900     982.1       49    SwPowerCap   |===============                 |
    1436.786      915     982.1       49    SwPowerCap   |===============                 |
    1486.842      915     984.5       49    SwPowerCap   |===============                 |
    1537.627      915     984.5       49    SwPowerCap   |===============                 |
    1588.672      915     977.3       49    SwPowerCap   |===============                 |
    1639.460      877     977.3       49    SwPowerCap   |==============                  |
    1690.530      877     981.4       50    SwPowerCap   |==============                  |
    1741.273     1005     983.0       50    SwPowerCap   |================                |
    1792.283     1005     983.0       49    SwPowerCap   |================                |
    1843.055      840     991.8       50    SwPowerCap   |==============                  |
    1894.038      840     991.8       50    SwPowerCap   |==============                  |
    1944.797      975     986.1       49    SwPowerCap   |================                |
    1994.881      975     986.1       49    SwPowerCap   |================                |
    2045.682      840     999.0       50    SwPowerCap   |==============                  |
    2096.667      840     999.0       50    SwPowerCap   |==============                  |
    2147.457      945     989.2       50    SwPowerCap   |===============                 |
    2198.374      945     989.2       50    SwPowerCap   |===============                 |
    2248.729      922     998.4       50    SwPowerCap   |===============                 |
    2299.663      922     998.4       50    SwPowerCap   |===============                 |
    2350.519      967     992.2       50    SwPowerCap   |================                |
    2401.482      967     992.2       50    SwPowerCap   |================                |
    2452.387      817     988.1       51    SwPowerCap   |=============                   |
    2503.346      817     988.1       51    SwPowerCap   |=============                   |
    2554.218     1027     991.9       50    SwPowerCap   |=================               |
    2605.145     1027     991.9       50    SwPowerCap   |=================               |
    2655.955      967     994.6       51    SwPowerCap   |================                |
    2706.866      967     994.6       51    SwPowerCap   |================                |
    2757.804      855     992.6       50    SwPowerCap   |==============                  |
    2808.736      855     992.6       50    SwPowerCap   |==============                  |
    2859.686      855     992.7       51    SwPowerCap   |==============                  |
    2912.533      855     992.7       51    SwPowerCap   |==============                  |
    2968.674      967     990.3       50    SwPowerCap   |================                |
    3019.434      967     990.3       50    SwPowerCap   |================                |
    3070.370      930     989.8       51    SwPowerCap   |===============                 |
    3121.154      930     989.8       51    SwPowerCap   |===============                 |
    3172.223      952     991.7       51    SwPowerCap   |================                |
    3222.930      952     991.7       51    SwPowerCap   |================                |
    3273.963      877     994.1       51    SwPowerCap   |==============                  |
    3324.663      877     994.1       51    SwPowerCap   |==============                  |
    3375.716      915     992.4       51    SwPowerCap   |===============                 |
    3426.409      915     992.4       51    SwPowerCap   |===============                 |
    3477.448      960     995.6       51    SwPowerCap   |================                |
    3528.148      960     995.6       51    SwPowerCap   |================                |
    3579.086      960     989.6       51    SwPowerCap   |================                |
    3629.809      960     989.6       51    SwPowerCap   |================                |
    3680.697      915     994.0       51    SwPowerCap   |===============                 |
    3731.405      915     994.0       51    SwPowerCap   |===============                 |
    3782.366      922     992.1       51    SwPowerCap   |===============                 |
    3840.143      960     992.1       51    SwPowerCap   |================                |
    3894.262      960     989.2       52    SwPowerCap   |================                |
    3945.042      960     991.2       51    SwPowerCap   |================                |
    3996.087      960     991.2       51    SwPowerCap   |================                |
    4046.797      945     987.7       51    SwPowerCap   |===============                 |
    4097.785      945     987.7       51    SwPowerCap   |===============                 |
    4148.462      930     988.8       52    SwPowerCap   |===============                 |
    4199.487      930     988.8       52    SwPowerCap   |===============                 |
    4250.204      915     988.7       52    SwPowerCap   |===============                 |
    4301.228      915     988.7       52    SwPowerCap   |===============                 |
    4351.962      907     991.0       52    SwPowerCap   |===============                 |
    4402.968      907     991.0       52    SwPowerCap   |===============                 |
    4453.687      885     989.6       52    SwPowerCap   |==============                  |
    4504.702      885     989.6       52    SwPowerCap   |==============                  |
    4555.425      930     992.7       52    SwPowerCap   |===============                 |
    4606.345      930     992.7       52    SwPowerCap   |===============                 |
    4657.061      892     988.6       52    SwPowerCap   |===============                 |
    4707.920      892     988.6       52    SwPowerCap   |===============                 |
    4758.605      930     986.5       52    SwPowerCap   |===============                 |
    4809.522      930     986.5       52    SwPowerCap   |===============                 |
    4860.209      945     986.2       52    SwPowerCap   |===============                 |
    4913.211      945     986.2       52    SwPowerCap   |===============                 |
    4964.106      862     988.7       52    SwPowerCap   |==============                  |
    5015.011      862     988.7       52    SwPowerCap   |==============                  |
    5065.809      847     989.1       52    SwPowerCap   |==============                  |
    5116.822      847     989.1       52    SwPowerCap   |==============                  |
    5167.633      915     989.7       52    SwPowerCap   |===============                 |
    5218.662      915     989.7       52    SwPowerCap   |===============                 |
    5269.400      862     987.7       52    SwPowerCap   |==============                  |
    5320.415      862     987.7       52    SwPowerCap   |==============                  |
    5374.353      915     985.9       52    SwPowerCap   |===============                 |
    5426.266      915     985.9       52    SwPowerCap   |===============                 |
    5477.198      900     987.0       52    SwPowerCap   |===============                 |
Average Runtime: 66420.5 us
Average Throughput: 1059.44 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 5453.524 ms (107 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5414 J (avg 992.9 W over window)
SM Clock: avg 926.8 MHz sd 184.7 MHz min 720 MHz max 1965 MHz
Power: avg 914.9 W min 211.712 W max 1002.55 W
Temp: avg 45.1 C min 31 C max 48 C
Throttle: SwPowerCap

Trace (107 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.243     1965     211.7       31          none   |================================|
      51.431     1965     262.2       31          none   |================================|
     102.389     1965     262.2       31          none   |================================|
     153.189      862     330.6       38    SwPowerCap   |==============                  |
     204.103      862     330.6       38    SwPowerCap   |==============                  |
     255.006      990     412.6       39    SwPowerCap   |================                |
     305.877      990     412.6       39    SwPowerCap   |================                |
     356.811      840     510.1       41    SwPowerCap   |==============                  |
     407.669      840     510.1       41    SwPowerCap   |==============                  |
     458.610      945     598.0       42    SwPowerCap   |===============                 |
     509.547      945     598.0       42    SwPowerCap   |===============                 |
     560.503      825     673.8       42    SwPowerCap   |=============                   |
     611.344      825     673.8       42    SwPowerCap   |=============                   |
     662.259      795     747.4       43    SwPowerCap   |=============                   |
     713.077      795     747.4       43    SwPowerCap   |=============                   |
     763.939      885     824.6       44    SwPowerCap   |==============                  |
     814.896      885     824.6       44    SwPowerCap   |==============                  |
     865.799      937     899.3       44    SwPowerCap   |===============                 |
     916.511      937     899.3       44    SwPowerCap   |===============                 |
     967.488      900     970.7       45    SwPowerCap   |===============                 |
    1018.325      900     970.7       45    SwPowerCap   |===============                 |
    1069.398      945    1001.9       45    SwPowerCap   |===============                 |
    1120.148      945    1001.9       45    SwPowerCap   |===============                 |
    1171.227      720    1002.6       44    SwPowerCap   |============                    |
    1221.987      720    1002.6       44    SwPowerCap   |============                    |
    1272.044      825     993.4       44    SwPowerCap   |=============                   |
    1322.836      825     993.4       44    SwPowerCap   |=============                   |
    1373.082      892     989.0       45    SwPowerCap   |===============                 |
    1423.965      892     989.0       45    SwPowerCap   |===============                 |
    1474.976      967     982.3       46    SwPowerCap   |================                |
    1525.736      967     982.3       46    SwPowerCap   |================                |
    1576.678      930     982.0       45    SwPowerCap   |===============                 |
    1628.431      930     982.0       45    SwPowerCap   |===============                 |
    1679.308      892     986.5       46    SwPowerCap   |===============                 |
    1730.099      892     986.5       46    SwPowerCap   |===============                 |
    1781.112      952     991.6       46    SwPowerCap   |================                |
    1832.015      952     991.6       46    SwPowerCap   |================                |
    1882.970      825     992.6       45    SwPowerCap   |=============                   |
    1933.758      825     992.6       45    SwPowerCap   |=============                   |
    1984.747      960     994.2       46    SwPowerCap   |================                |
    2035.528      960     994.2       46    SwPowerCap   |================                |
    2086.605      885     994.2       46    SwPowerCap   |==============                  |
    2138.430      885     994.2       46    SwPowerCap   |==============                  |
    2189.632      840     986.9       45    SwPowerCap   |==============                  |
    2240.396      840     986.9       45    SwPowerCap   |==============                  |
    2290.457      952     989.1       46    SwPowerCap   |================                |
    2341.225      952     989.1       46    SwPowerCap   |================                |
    2391.391      967     992.1       46    SwPowerCap   |================                |
    2442.186      967     992.1       46    SwPowerCap   |================                |
    2493.262      922     993.5       46    SwPowerCap   |===============                 |
    2544.057      922     993.5       46    SwPowerCap   |===============                 |
    2594.982      907     996.3       46    SwPowerCap   |===============                 |
    2645.791      907     996.3       46    SwPowerCap   |===============                 |
    2696.783      825     988.9       46    SwPowerCap   |=============                   |
    2747.507      825     988.9       46    SwPowerCap   |=============                   |
    2797.696      877     987.0       46    SwPowerCap   |==============                  |
    2848.487      877     987.0       46    SwPowerCap   |==============                  |
    2899.452      862     983.2       46    SwPowerCap   |==============                  |
    2950.212      907     983.2       46    SwPowerCap   |===============                 |
    3001.213      907     989.2       46    SwPowerCap   |===============                 |
    3052.043      907     989.2       46    SwPowerCap   |===============                 |
    3103.037      907     985.4       46    SwPowerCap   |===============                 |
    3153.747      907     990.6       47    SwPowerCap   |===============                 |
    3204.774      907     990.6       47    SwPowerCap   |===============                 |
    3255.514      855     991.8       46    SwPowerCap   |==============                  |
    3306.574      855     991.8       46    SwPowerCap   |==============                  |
    3357.258      922     990.7       46    SwPowerCap   |===============                 |
    3408.260      922     990.7       46    SwPowerCap   |===============                 |
    3459.008      862     989.3       47    SwPowerCap   |==============                  |
    3509.973      862     989.3       47    SwPowerCap   |==============                  |
    3560.739      937     987.0       47    SwPowerCap   |===============                 |
    3611.631      937     987.0       47    SwPowerCap   |===============                 |
    3662.406      930     993.4       47    SwPowerCap   |===============                 |
    3713.490      930     993.4       47    SwPowerCap   |===============                 |
    3764.365      855     994.9       46    SwPowerCap   |==============                  |
    3815.317      855     994.9       46    SwPowerCap   |==============                  |
    3874.258      937     993.2       47    SwPowerCap   |===============                 |
    3925.184      937     993.2       47    SwPowerCap   |===============                 |
    3975.946      937     993.1       47    SwPowerCap   |===============                 |
    4027.047      937     993.1       47    SwPowerCap   |===============                 |
    4077.979      975     992.2       47    SwPowerCap   |================                |
    4128.929      975     992.2       47    SwPowerCap   |================                |
    4179.710      885     992.7       47    SwPowerCap   |==============                  |
    4230.777      885     992.7       47    SwPowerCap   |==============                  |
    4281.498      862     994.9       47    SwPowerCap   |==============                  |
    4332.553      862     994.9       47    SwPowerCap   |==============                  |
    4383.307      877     991.4       47    SwPowerCap   |==============                  |
    4434.310      877     991.4       47    SwPowerCap   |==============                  |
    4486.092      900     992.6       47    SwPowerCap   |===============                 |
    4537.016      900     992.6       47    SwPowerCap   |===============                 |
    4587.772      900     991.5       47    SwPowerCap   |===============                 |
    4638.573      900     991.5       47    SwPowerCap   |===============                 |
    4689.458      975     995.5       48    SwPowerCap   |================                |
    4740.252      975     995.5       48    SwPowerCap   |================                |
    4791.081      840     991.8       47    SwPowerCap   |==============                  |
    4842.006      840     991.8       47    SwPowerCap   |==============                  |
    4892.806      982     990.7       48    SwPowerCap   |================                |
    4943.624      982     990.7       48    SwPowerCap   |================                |
    4994.464      892     990.0       47    SwPowerCap   |===============                 |
    5045.373      892     990.0       47    SwPowerCap   |===============                 |
    5096.245      885     991.0       47    SwPowerCap   |==============                  |
    5147.149      885     991.0       47    SwPowerCap   |==============                  |
    5198.021      817     988.9       47    SwPowerCap   |=============                   |
    5248.827      817     988.9       47    SwPowerCap   |=============                   |
    5300.796      817     981.0       47    SwPowerCap   |=============                   |
    5351.521      990     981.0       47    SwPowerCap   |================                |
    5402.573      990     989.9       48    SwPowerCap   |================                |
Average Runtime: 65615.7 us
Average Throughput: 1072.44 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 5367.232 ms (105 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5289 J (avg 985.4 W over window)
SM Clock: avg 943.4 MHz sd 177.6 MHz min 862 MHz max 1965 MHz
Power: avg 908.5 W min 200.759 W max 1007.69 W
Temp: avg 44.9 C min 32 C max 48 C
Throttle: SwPowerCap

Trace (105 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.178     1965     200.8       32          none   |================================|
      54.592     1965     211.0       32          none   |================================|
     105.608     1965     211.0       32          none   |================================|
     156.508      915     305.2       38          none   |===============                 |
     207.532      915     305.2       38          none   |===============                 |
     258.452      967     390.2       40    SwPowerCap   |================                |
     309.331      967     390.2       40    SwPowerCap   |================                |
     360.240      952     469.3       41    SwPowerCap   |================                |
     412.116      967     469.3       41    SwPowerCap   |================                |
     462.941      967     552.1       42    SwPowerCap   |================                |
     513.222      967     552.1       42    SwPowerCap   |================                |
     565.348      967     638.5       43    SwPowerCap   |================                |
     616.159      900     715.3       42    SwPowerCap   |===============                 |
     667.055      900     715.3       42    SwPowerCap   |===============                 |
     717.850      915     789.2       43    SwPowerCap   |===============                 |
     768.717      915     789.2       43    SwPowerCap   |===============                 |
     819.582      930     863.3       43    SwPowerCap   |===============                 |
     870.326      930     863.3       43    SwPowerCap   |===============                 |
     921.317      870     938.3       44    SwPowerCap   |==============                  |
     973.135      870     938.3       44    SwPowerCap   |==============                  |
    1023.884      862    1007.7       44    SwPowerCap   |==============                  |
    1074.819      862    1007.7       44    SwPowerCap   |==============                  |
    1125.588      892     996.5       44    SwPowerCap   |===============                 |
    1176.536      892     996.5       44    SwPowerCap   |===============                 |
    1227.284      922     996.7       44    SwPowerCap   |===============                 |
    1279.331      922     996.7       44    SwPowerCap   |===============                 |
    1330.085      900     991.4       45    SwPowerCap   |===============                 |
    1381.144      900     991.4       45    SwPowerCap   |===============                 |
    1432.892      937     987.4       44    SwPowerCap   |===============                 |
    1483.955      937     987.4       44    SwPowerCap   |===============                 |
    1534.718      930     984.4       45    SwPowerCap   |===============                 |
    1585.821      930     984.4       45    SwPowerCap   |===============                 |
    1636.584      892     988.6       45    SwPowerCap   |===============                 |
    1687.581      892     988.6       45    SwPowerCap   |===============                 |
    1738.347      900     989.3       45    SwPowerCap   |===============                 |
    1789.395      900     989.3       45    SwPowerCap   |===============                 |
    1840.166      915     988.1       45    SwPowerCap   |===============                 |
    1891.183      915     988.1       45    SwPowerCap   |===============                 |
    1942.024      945     989.6       45    SwPowerCap   |===============                 |
    1992.912      945     989.6       45    SwPowerCap   |===============                 |
    2043.199      870     991.2       45    SwPowerCap   |==============                  |
    2094.114      870     991.2       45    SwPowerCap   |==============                  |
    2144.826      885     988.8       45    SwPowerCap   |==============                  |
    2195.782      885     988.8       45    SwPowerCap   |==============                  |
    2254.603      885     989.8       46    SwPowerCap   |==============                  |
    2305.582      885     989.8       46    SwPowerCap   |==============                  |
    2356.270      907     991.1       45    SwPowerCap   |===============                 |
    2407.232      907     991.1       45    SwPowerCap   |===============                 |
    2457.899      952     993.7       46    SwPowerCap   |================                |
    2508.938      952     993.7       46    SwPowerCap   |================                |
    2561.715      877     990.4       46    SwPowerCap   |==============                  |
    2612.644      915     990.4       46    SwPowerCap   |===============                 |
    2663.510      915     991.5       46    SwPowerCap   |===============                 |
    2714.471      937     991.5       46    SwPowerCap   |===============                 |
    2765.414      937     995.2       46    SwPowerCap   |===============                 |
    2816.304      900     993.7       46    SwPowerCap   |===============                 |
    2866.774      900     993.7       46    SwPowerCap   |===============                 |
    2917.676      915     990.7       46    SwPowerCap   |===============                 |
    2968.549      915     990.7       46    SwPowerCap   |===============                 |
    3019.304      945     989.3       46    SwPowerCap   |===============                 |
    3070.113      945     989.3       46    SwPowerCap   |===============                 |
    3120.972      900     989.2       46    SwPowerCap   |===============                 |
    3171.872      900     989.2       46    SwPowerCap   |===============                 |
    3222.794      930     985.7       46    SwPowerCap   |===============                 |
    3273.644      930     985.7       46    SwPowerCap   |===============                 |
    3324.486      870     988.4       46    SwPowerCap   |==============                  |
    3375.336      870     988.4       46    SwPowerCap   |==============                  |
    3426.176      907     985.6       46    SwPowerCap   |===============                 |
    3477.025      907     985.6       46    SwPowerCap   |===============                 |
    3527.920      892     985.3       47    SwPowerCap   |===============                 |
    3578.702      892     985.3       47    SwPowerCap   |===============                 |
    3629.549      900     984.7       46    SwPowerCap   |===============                 |
    3680.275      900     984.7       46    SwPowerCap   |===============                 |
    3731.118      960     982.9       47    SwPowerCap   |================                |
    3781.914      960     982.9       47    SwPowerCap   |================                |
    3832.704      900     987.2       47    SwPowerCap   |===============                 |
    3883.586      900     987.2       47    SwPowerCap   |===============                 |
    3934.429      922     985.6       47    SwPowerCap   |===============                 |
    3988.368      922     985.6       47    SwPowerCap   |===============                 |
    4042.242      885     989.2       47    SwPowerCap   |==============                  |
    4093.117      885     989.2       47    SwPowerCap   |==============                  |
    4143.951      900     987.8       47    SwPowerCap   |===============                 |
    4194.845      900     987.8       47    SwPowerCap   |===============                 |
    4245.672      960     987.7       47    SwPowerCap   |================                |
    4296.662      960     987.7       47    SwPowerCap   |================                |
    4347.412      952     987.2       47    SwPowerCap   |================                |
    4399.425      952     987.2       47    SwPowerCap   |================                |
    4450.172      892     988.4       47    SwPowerCap   |===============                 |
    4501.208      892     988.4       47    SwPowerCap   |===============                 |
    4551.961      915     989.5       46    SwPowerCap   |===============                 |
    4602.986      915     989.5       46    SwPowerCap   |===============                 |
    4653.727      885     989.4       47    SwPowerCap   |==============                  |
    4704.118      885     989.4       47    SwPowerCap   |==============                  |
    4754.907      870     985.7       47    SwPowerCap   |==============                  |
    4805.852      870     985.7       47    SwPowerCap   |==============                  |
    4856.636      877     984.6       47    SwPowerCap   |==============                  |
    4907.741      877     984.6       47    SwPowerCap   |==============                  |
    4958.548      907     988.2       47    SwPowerCap   |===============                 |
    5009.659      907     988.2       47    SwPowerCap   |===============                 |
    5060.502      975     984.4       48    SwPowerCap   |================                |
    5111.602      975     984.4       48    SwPowerCap   |================                |
    5162.352      900     989.2       48    SwPowerCap   |===============                 |
    5213.439      900     989.2       48    SwPowerCap   |===============                 |
    5265.283      967     988.7       48    SwPowerCap   |================                |
    5316.327      892     988.7       48    SwPowerCap   |===============                 |
Average Runtime: 64698.5 us
Average Throughput: 1087.64 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 5842.124 ms (114 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5811 J (avg 994.7 W over window)
SM Clock: avg 879.6 MHz sd 153.0 MHz min 727 MHz max 1965 MHz
Power: avg 924.7 W min 228.701 W max 1013.38 W
Temp: avg 45.4 C min 32 C max 48 C
Throttle: SwPowerCap

Trace (114 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.266     1965     228.7       32          none   |================================|
      54.595     1965     228.7       32          none   |================================|
     105.394      832     318.2       38    SwPowerCap   |==============                  |
     156.435      832     318.2       38    SwPowerCap   |==============                  |
     207.207      915     385.7       38    SwPowerCap   |===============                 |
     258.270      915     385.7       38    SwPowerCap   |===============                 |
     309.032      945     467.9       40    SwPowerCap   |===============                 |
     360.056      945     467.9       40    SwPowerCap   |===============                 |
     410.846      832     556.6       42    SwPowerCap   |==============                  |
     461.893      832     556.6       42    SwPowerCap   |==============                  |
     512.690      847     635.1       42    SwPowerCap   |==============                  |
     563.620      847     635.1       42    SwPowerCap   |==============                  |
     613.673      892     721.6       43    SwPowerCap   |===============                 |
     664.654      892     721.6       43    SwPowerCap   |===============                 |
     715.627      975     801.5       43    SwPowerCap   |================                |
     767.478      975     801.5       43    SwPowerCap   |================                |
     818.411      825     880.8       44    SwPowerCap   |=============                   |
     869.109      825     880.8       44    SwPowerCap   |=============                   |
     920.042      825     937.5       44    SwPowerCap   |=============                   |
     970.925      825     937.5       44    SwPowerCap   |=============                   |
    1021.796      855    1010.6       45    SwPowerCap   |==============                  |
    1072.768      855    1010.6       45    SwPowerCap   |==============                  |
    1123.673      877    1013.4       44    SwPowerCap   |==============                  |
    1174.625      877    1013.4       44    SwPowerCap   |==============                  |
    1225.597      885    1005.3       44    SwPowerCap   |==============                  |
    1276.566      885    1005.3       44    SwPowerCap   |==============                  |
    1327.534      855    1005.8       45    SwPowerCap   |==============                  |
    1379.431      855    1005.8       45    SwPowerCap   |==============                  |
    1430.399      922     992.7       45    SwPowerCap   |===============                 |
    1481.354      922     992.7       45    SwPowerCap   |===============                 |
    1532.338      922     999.7       45    SwPowerCap   |===============                 |
    1582.409      922     999.7       45    SwPowerCap   |===============                 |
    1633.332      915     997.3       45    SwPowerCap   |===============                 |
    1684.300      915     997.3       45    SwPowerCap   |===============                 |
    1735.174      825    1003.2       46    SwPowerCap   |=============                   |
    1786.127      825    1003.2       46    SwPowerCap   |=============                   |
    1837.949      787     995.8       45    SwPowerCap   |=============                   |
    1888.783      787     995.8       45    SwPowerCap   |=============                   |
    1939.651      892     996.0       45    SwPowerCap   |===============                 |
    1990.556      892     996.0       45    SwPowerCap   |===============                 |
    2041.389      922     992.7       46    SwPowerCap   |===============                 |
    2092.350      922     992.7       46    SwPowerCap   |===============                 |
    2144.256      915     991.8       46    SwPowerCap   |===============                 |
    2195.200      915     991.8       46    SwPowerCap   |===============                 |
    2246.132      847     998.1       46    SwPowerCap   |==============                  |
    2297.101      847     998.1       46    SwPowerCap   |==============                  |
    2348.031      900     994.5       46    SwPowerCap   |===============                 |
    2398.960      900     994.5       46    SwPowerCap   |===============                 |
    2449.858      870     997.1       46    SwPowerCap   |==============                  |
    2500.696      870     997.1       46    SwPowerCap   |==============                  |
    2551.579      802     988.6       46    SwPowerCap   |=============                   |
    2601.628      802     988.6       46    SwPowerCap   |=============                   |
    2652.527      892     991.9       46    SwPowerCap   |===============                 |
    2703.476      802     991.9       46    SwPowerCap   |=============                   |
    2754.397      802     990.0       46    SwPowerCap   |=============                   |
    2805.299      862     990.0       46    SwPowerCap   |==============                  |
    2856.200      862     988.7       46    SwPowerCap   |==============                  |
    2907.050      847     993.2       46    SwPowerCap   |==============                  |
    2957.905      847     993.2       46    SwPowerCap   |==============                  |
    3008.724      877     992.1       46    SwPowerCap   |==============                  |
    3059.569      877     992.1       46    SwPowerCap   |==============                  |
    3110.459      840     996.0       47    SwPowerCap   |==============                  |
    3161.344      840     996.0       47    SwPowerCap   |==============                  |
    3212.321      810     992.8       46    SwPowerCap   |=============                   |
    3263.258      810     992.8       46    SwPowerCap   |=============                   |
    3314.201      825     994.3       47    SwPowerCap   |=============                   |
    3370.193      825     994.3       47    SwPowerCap   |=============                   |
    3421.186      900     993.0       47    SwPowerCap   |===============                 |
    3472.060      900     993.0       47    SwPowerCap   |===============                 |
    3522.952      900     992.2       47    SwPowerCap   |===============                 |
    3573.876      900     992.2       47    SwPowerCap   |===============                 |
    3624.742      780     997.4       47    SwPowerCap   |=============                   |
    3678.885      780     997.4       47    SwPowerCap   |=============                   |
    3729.622      877     990.0       46    SwPowerCap   |==============                  |
    3780.576      877     990.0       46    SwPowerCap   |==============                  |
    3831.337      750     995.4       47    SwPowerCap   |============                    |
    3882.265      750     995.4       47    SwPowerCap   |============                    |
    3933.025      817     991.6       46    SwPowerCap   |=============                   |
    3983.932      817     991.6       46    SwPowerCap   |=============                   |
    4034.722      892     990.6       47    SwPowerCap   |===============                 |
    4085.682      892     990.6       47    SwPowerCap   |===============                 |
    4138.479      840     990.5       47    SwPowerCap   |==============                  |
    4189.474      840     990.5       47    SwPowerCap   |==============                  |
    4240.284      922     990.0       47    SwPowerCap   |===============                 |
    4291.339      922     990.0       47    SwPowerCap   |===============                 |
    4342.130      922     998.3       48    SwPowerCap   |===============                 |
    4393.148      922     998.3       48    SwPowerCap   |===============                 |
    4443.951      727     995.3       47    SwPowerCap   |============                    |
    4498.867      727     995.3       47    SwPowerCap   |============                    |
    4549.692      915     997.9       47    SwPowerCap   |===============                 |
    4600.612      915     997.9       47    SwPowerCap   |===============                 |
    4655.553      787     993.2       48    SwPowerCap   |=============                   |
    4706.453      832     993.2       48    SwPowerCap   |==============                  |
    4760.423      832     998.2       47    SwPowerCap   |==============                  |
    4811.333      832     992.6       48    SwPowerCap   |==============                  |
    4862.269      832     992.6       48    SwPowerCap   |==============                  |
    4913.083      907     992.7       47    SwPowerCap   |===============                 |
    4963.902      907     992.7       47    SwPowerCap   |===============                 |
    5014.787      870     996.0       48    SwPowerCap   |==============                  |
    5065.580      870     996.0       48    SwPowerCap   |==============                  |
    5116.548      855     996.6       47    SwPowerCap   |==============                  |
    5167.494      855     996.6       47    SwPowerCap   |==============                  |
    5218.450      870     996.3       47    SwPowerCap   |==============                  |
    5269.328      870     996.3       47    SwPowerCap   |==============                  |
    5320.288      810     987.9       48    SwPowerCap   |=============                   |
    5375.323      810     987.9       48    SwPowerCap   |=============                   |
    5426.201      877     992.5       47    SwPowerCap   |==============                  |
    5477.087      877     992.5       47    SwPowerCap   |==============                  |
    5527.927      825     994.0       48    SwPowerCap   |=============                   |
    5578.954      825     994.0       48    SwPowerCap   |=============                   |
    5629.783      810     988.4       48    SwPowerCap   |=============                   |
    5685.690      810     988.4       48    SwPowerCap   |=============                   |
    5736.580      862     992.6       48    SwPowerCap   |==============                  |
    5787.446      862     992.6       48    SwPowerCap   |==============                  |
Average Runtime: 70425.7 us
Average Throughput: 999.192 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 5824.473 ms (114 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5759 J (avg 988.8 W over window)
SM Clock: avg 882.0 MHz sd 151.3 MHz min 735 MHz max 1965 MHz
Power: avg 925.8 W min 220.32 W max 1014.5 W
Temp: avg 45.9 C min 32 C max 48 C
Throttle: SwPowerCap

Trace (114 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.224     1965     220.3       32          none   |================================|
      71.027     1965     220.3       32          none   |================================|
     121.907      810     310.9       38    SwPowerCap   |=============                   |
     172.798      810     310.9       38    SwPowerCap   |=============                   |
     223.625      900     379.6       41    SwPowerCap   |===============                 |
     274.439      900     379.6       41    SwPowerCap   |===============                 |
     325.223      945     480.2       42    SwPowerCap   |===============                 |
     376.047      945     480.2       42    SwPowerCap   |===============                 |
     426.789      877     563.3       43    SwPowerCap   |==============                  |
     477.623      877     563.3       43    SwPowerCap   |==============                  |
     528.521      757     640.0       42    SwPowerCap   |============                    |
     579.391      757     640.0       42    SwPowerCap   |============                    |
     630.284      787     700.5       42    SwPowerCap   |=============                   |
     681.123      787     700.5       42    SwPowerCap   |=============                   |
     732.000      877     780.1       44    SwPowerCap   |==============                  |
     783.826      877     780.1       44    SwPowerCap   |==============                  |
     834.658      855     874.4       44    SwPowerCap   |==============                  |
     888.535      855     874.4       44    SwPowerCap   |==============                  |
     939.341      885     946.5       44    SwPowerCap   |==============                  |
     990.223      885     946.5       44    SwPowerCap   |==============                  |
    1041.134      907    1014.5       45    SwPowerCap   |===============                 |
    1092.024      907    1014.5       45    SwPowerCap   |===============                 |
    1142.938      922    1005.8       45    SwPowerCap   |===============                 |
    1193.737      922    1005.8       45    SwPowerCap   |===============                 |
    1244.578      825    1000.4       45    SwPowerCap   |=============                   |
    1295.409      825    1000.4       45    SwPowerCap   |=============                   |
    1346.170      900     996.2       46    SwPowerCap   |===============                 |
    1396.956      900     996.2       46    SwPowerCap   |===============                 |
    1447.693      825     990.6       45    SwPowerCap   |=============                   |
    1498.688      825     990.6       45    SwPowerCap   |=============                   |
    1549.513      915     992.8       46    SwPowerCap   |===============                 |
    1600.289      915     992.8       46    SwPowerCap   |===============                 |
    1651.144      832     997.1       46    SwPowerCap   |==============                  |
    1701.914      832     997.1       46    SwPowerCap   |==============                  |
    1752.782      922     999.0       46    SwPowerCap   |===============                 |
    1803.496      922     999.0       46    SwPowerCap   |===============                 |
    1854.334      832     998.9       46    SwPowerCap   |==============                  |
    1905.020      847     998.9       46    SwPowerCap   |==============                  |
    1955.934      847    1001.6       46    SwPowerCap   |==============                  |
    2006.658      892    1001.6       46    SwPowerCap   |===============                 |
    2059.601      892    1000.6       46    SwPowerCap   |===============                 |
    2110.218      922     999.3       46    SwPowerCap   |===============                 |
    2161.098      922     999.3       46    SwPowerCap   |===============                 |
    2212.750      825     999.1       46    SwPowerCap   |=============                   |
    2263.597      825     999.1       46    SwPowerCap   |=============                   |
    2314.232      810     996.5       46    SwPowerCap   |=============                   |
    2365.055      810     996.5       46    SwPowerCap   |=============                   |
    2415.711      862     995.6       46    SwPowerCap   |==============                  |
    2466.492      862     995.6       46    SwPowerCap   |==============                  |
    2517.377      892     998.6       47    SwPowerCap   |===============                 |
    2568.125      892     998.6       47    SwPowerCap   |===============                 |
    2618.877      907     995.8       46    SwPowerCap   |===============                 |
    2669.582      907     995.8       46    SwPowerCap   |===============                 |
    2720.336      825     995.1       47    SwPowerCap   |=============                   |
    2772.121      825     995.1       47    SwPowerCap   |=============                   |
    2822.922      870     993.9       47    SwPowerCap   |==============                  |
    2873.736      870     993.9       47    SwPowerCap   |==============                  |
    2924.546      892     993.0       47    SwPowerCap   |===============                 |
    2975.381      892     993.0       47    SwPowerCap   |===============                 |
    3026.213      832     992.6       47    SwPowerCap   |==============                  |
    3077.096      832     992.6       47    SwPowerCap   |==============                  |
    3127.984      907     992.5       47    SwPowerCap   |===============                 |
    3178.809      907     992.5       47    SwPowerCap   |===============                 |
    3229.717      802     996.4       47    SwPowerCap   |=============                   |
    3280.652      802     996.4       47    SwPowerCap   |=============                   |
    3331.474      907     995.8       47    SwPowerCap   |===============                 |
    3382.333      907     995.8       47    SwPowerCap   |===============                 |
    3433.084      855     997.8       47    SwPowerCap   |==============                  |
    3483.908      855     997.8       47    SwPowerCap   |==============                  |
    3534.880      832     997.6       47    SwPowerCap   |==============                  |
    3585.744      832     997.6       47    SwPowerCap   |==============                  |
    3636.571      915     999.6       47    SwPowerCap   |===============                 |
    3687.277      915     999.6       47    SwPowerCap   |===============                 |
    3738.112      802    1000.4       47    SwPowerCap   |=============                   |
    3788.868      802    1000.4       47    SwPowerCap   |=============                   |
    3839.679      885     998.4       47    SwPowerCap   |==============                  |
    3890.503      885     998.4       47    SwPowerCap   |==============                  |
    3941.339      802    1000.4       47    SwPowerCap   |=============                   |
    3992.156      802    1000.4       47    SwPowerCap   |=============                   |
    4042.979      892     999.4       47    SwPowerCap   |===============                 |
    4093.846      892     999.4       47    SwPowerCap   |===============                 |
    4144.720      877     999.0       48    SwPowerCap   |==============                  |
    4196.629      877     999.0       48    SwPowerCap   |==============                  |
    4247.688      840     995.7       48    SwPowerCap   |==============                  |
    4298.545      840     995.7       48    SwPowerCap   |==============                  |
    4349.276      892     997.3       48    SwPowerCap   |===============                 |
    4400.099      892     997.3       48    SwPowerCap   |===============                 |
    4450.858      885     997.1       48    SwPowerCap   |==============                  |
    4501.733      885     997.1       48    SwPowerCap   |==============                  |
    4552.522      907     995.0       48    SwPowerCap   |===============                 |
    4603.340      907     995.0       48    SwPowerCap   |===============                 |
    4654.220      922     999.6       48    SwPowerCap   |===============                 |
    4704.984      922     999.6       48    SwPowerCap   |===============                 |
    4755.737      735     999.0       47    SwPowerCap   |============                    |
    4806.516      847     999.0       47    SwPowerCap   |==============                  |
    4858.275      847     998.5       48    SwPowerCap   |==============                  |
    4909.102      825     998.5       48    SwPowerCap   |=============                   |
    4959.966      825     996.4       48    SwPowerCap   |=============                   |
    5010.862      847     995.3       48    SwPowerCap   |==============                  |
    5061.632      847     995.3       48    SwPowerCap   |==============                  |
    5112.557      930     998.2       48    SwPowerCap   |===============                 |
    5163.378      930     998.2       48    SwPowerCap   |===============                 |
    5214.254      877     998.3       48    SwPowerCap   |==============                  |
    5265.099      877     998.3       48    SwPowerCap   |==============                  |
    5315.957      817     997.6       48    SwPowerCap   |=============                   |
    5366.762      817     997.6       48    SwPowerCap   |=============                   |
    5417.685      840     995.7       47    SwPowerCap   |==============                  |
    5468.506      840     995.7       47    SwPowerCap   |==============                  |
    5519.530      825     994.9       48    SwPowerCap   |=============                   |
    5570.349      825     994.9       48    SwPowerCap   |=============                   |
    5621.160      802     991.2       48    SwPowerCap   |=============                   |
    5672.018      802     991.2       48    SwPowerCap   |=============                   |
    5722.696      877     987.7       48    SwPowerCap   |==============                  |
    5773.509      877     987.7       48    SwPowerCap   |==============                  |
Average Runtime: 70271.8 us
Average Throughput: 1001.38 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 5303.056 ms (102 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5273 J (avg 994.4 W over window)
SM Clock: avg 968.9 MHz sd 180.8 MHz min 810 MHz max 1965 MHz
Power: avg 917.8 W min 252.006 W max 1022.34 W
Temp: avg 47.1 C min 32 C max 50 C
Throttle: SwPowerCap

Trace (102 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.195     1965     252.0       32          none   |================================|
      56.037     1965     269.0       38          none   |================================|
     106.653     1965     269.0       38          none   |================================|
     157.452      975     345.1       40    SwPowerCap   |================                |
     208.049      975     345.1       40    SwPowerCap   |================                |
     258.969      930     432.5       41    SwPowerCap   |===============                 |
     309.824      930     432.5       41    SwPowerCap   |===============                 |
     364.457     1035     497.9       43    SwPowerCap   |=================               |
     415.222     1035     497.9       43    SwPowerCap   |=================               |
     465.590      900     589.4       44    SwPowerCap   |===============                 |
     516.266      900     589.4       44    SwPowerCap   |===============                 |
     567.112     1035     658.0       44    SwPowerCap   |=================               |
     629.380      930     738.3       44    SwPowerCap   |===============                 |
     682.057      930     738.3       44    SwPowerCap   |===============                 |
     734.011      975     799.7       44    SwPowerCap   |================                |
     784.349      975     799.7       44    SwPowerCap   |================                |
     834.763      907     885.2       45    SwPowerCap   |===============                 |
     885.590      907     885.2       45    SwPowerCap   |===============                 |
     936.612      997     954.8       46    SwPowerCap   |================                |
     986.791      997     954.8       46    SwPowerCap   |================                |
    1037.830     1027    1022.3       46    SwPowerCap   |=================               |
    1088.342     1027    1022.3       46    SwPowerCap   |=================               |
    1138.627      952    1004.3       46    SwPowerCap   |================                |
    1188.802      952    1004.3       46    SwPowerCap   |================                |
    1239.297      892    1004.3       47    SwPowerCap   |===============                 |
    1294.116      892    1004.3       47    SwPowerCap   |===============                 |
    1351.316      990     998.4       47    SwPowerCap   |================                |
    1407.473      990     998.4       47    SwPowerCap   |================                |
    1471.753      937     996.0       47    SwPowerCap   |===============                 |
    1522.186      922     996.0       47    SwPowerCap   |===============                 |
    1578.141      922     985.7       47    SwPowerCap   |===============                 |
    1632.083      967     998.0       47    SwPowerCap   |================                |
    1687.566      967     998.0       47    SwPowerCap   |================                |
    1737.814      937     994.5       47    SwPowerCap   |===============                 |
    1803.923      937     994.5       47    SwPowerCap   |===============                 |
    1856.103      907     996.9       47    SwPowerCap   |===============                 |
    1906.307      907     996.9       47    SwPowerCap   |===============                 |
    1961.272      990     999.9       48    SwPowerCap   |================                |
    2013.603      990     999.9       48    SwPowerCap   |================                |
    2064.343      945     991.9       48    SwPowerCap   |===============                 |
    2115.204      945     991.9       48    SwPowerCap   |===============                 |
    2165.820      907     996.4       48    SwPowerCap   |===============                 |
    2216.522      907     996.4       48    SwPowerCap   |===============                 |
    2266.722      922     992.3       48    SwPowerCap   |===============                 |
    2317.373      922     992.3       48    SwPowerCap   |===============                 |
    2368.170      990     999.7       48    SwPowerCap   |================                |
    2418.460      990     999.7       48    SwPowerCap   |================                |
    2469.351      877     998.2       48    SwPowerCap   |==============                  |
    2519.856      900     998.2       48    SwPowerCap   |===============                 |
    2570.411      900    1000.0       47    SwPowerCap   |===============                 |
    2620.654      907    1000.0       47    SwPowerCap   |===============                 |
    2674.412      907     997.1       48    SwPowerCap   |===============                 |
    2725.548      990     997.1       49    SwPowerCap   |================                |
    2777.287      990     997.1       49    SwPowerCap   |================                |
    2827.440      810     999.9       48    SwPowerCap   |=============                   |
    2877.727      810     999.9       48    SwPowerCap   |=============                   |
    2928.746      937     996.1       48    SwPowerCap   |===============                 |
    2979.754      937     996.1       48    SwPowerCap   |===============                 |
    3030.622      945     998.2       49    SwPowerCap   |===============                 |
    3081.079      945     998.2       49    SwPowerCap   |===============                 |
    3131.263      907     998.4       49    SwPowerCap   |===============                 |
    3181.700      907     998.4       49    SwPowerCap   |===============                 |
    3232.384      982    1002.8       49    SwPowerCap   |================                |
    3283.397      982    1002.8       49    SwPowerCap   |================                |
    3336.517      982     994.4       49    SwPowerCap   |================                |
    3397.968      982     994.4       49    SwPowerCap   |================                |
    3451.919      870     994.6       48    SwPowerCap   |==============                  |
    3506.961      870     994.6       48    SwPowerCap   |==============                  |
    3558.255      960     992.2       49    SwPowerCap   |================                |
    3609.051      960     992.2       49    SwPowerCap   |================                |
    3661.371      907     990.7       49    SwPowerCap   |===============                 |
    3715.025      907     990.7       49    SwPowerCap   |===============                 |
    3766.095      907     993.2       49    SwPowerCap   |===============                 |
    3817.523      907     993.2       49    SwPowerCap   |===============                 |
    3867.860      930     988.5       49    SwPowerCap   |===============                 |
    3918.078      930     988.5       49    SwPowerCap   |===============                 |
    3969.122     1012     997.1       49    SwPowerCap   |================                |
    4019.901     1012     997.1       49    SwPowerCap   |================                |
    4070.024      870     994.6       49    SwPowerCap   |==============                  |
    4120.797      877     994.6       49    SwPowerCap   |==============                  |
    4171.106      877     991.2       48    SwPowerCap   |==============                  |
    4222.246      982     991.2       48    SwPowerCap   |================                |
    4273.246      982     988.1       49    SwPowerCap   |================                |
    4327.132      900     990.1       49    SwPowerCap   |===============                 |
    4378.377      900     990.1       49    SwPowerCap   |===============                 |
    4429.838      975     989.5       49    SwPowerCap   |================                |
    4480.388      975     989.5       49    SwPowerCap   |================                |
    4530.782      997     993.7       50    SwPowerCap   |================                |
    4581.147      997     993.7       50    SwPowerCap   |================                |
    4632.528      817     999.5       50    SwPowerCap   |=============                   |
    4691.527      817     999.5       49    SwPowerCap   |=============                   |
    4742.269      982     992.6       50    SwPowerCap   |================                |
    4793.063      982     992.6       50    SwPowerCap   |================                |
    4843.563      997    1002.1       49    SwPowerCap   |================                |
    4893.968      997    1002.1       49    SwPowerCap   |================                |
    4944.236      825     989.9       49    SwPowerCap   |=============                   |
    4995.264      825     989.9       49    SwPowerCap   |=============                   |
    5045.800      900     989.4       48    SwPowerCap   |===============                 |
    5096.895      900     989.4       48    SwPowerCap   |===============                 |
    5147.048      945     991.3       49    SwPowerCap   |===============                 |
    5197.836      945     991.3       49    SwPowerCap   |===============                 |
    5248.764      930     993.9       49    SwPowerCap   |===============                 |
Average Runtime: 64265.1 us
Average Throughput: 1094.98 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 5576.400 ms (109 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5531 J (avg 991.9 W over window)
SM Clock: avg 921.0 MHz sd 185.0 MHz min 727 MHz max 1965 MHz
Power: avg 915.3 W min 204.54 W max 1014.23 W
Temp: avg 45.0 C min 31 C max 48 C
Throttle: SwPowerCap

Trace (109 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.180     1965     204.5       31          none   |================================|
      51.385     1965     215.0       31          none   |================================|
     102.424     1965     215.0       31          none   |================================|
     153.213      907     305.5       38    SwPowerCap   |===============                 |
     204.096      907     305.5       38    SwPowerCap   |===============                 |
     254.979      907     391.0       39    SwPowerCap   |===============                 |
     306.902      885     391.0       39    SwPowerCap   |==============                  |
     357.871      885     473.3       40    SwPowerCap   |==============                  |
     408.790      930     556.7       41    SwPowerCap   |===============                 |
     459.713      930     556.7       41    SwPowerCap   |===============                 |
     510.644      907     636.9       42    SwPowerCap   |===============                 |
     561.598      907     636.9       42    SwPowerCap   |===============                 |
     612.476      885     710.1       42    SwPowerCap   |==============                  |
     663.413      885     710.1       42    SwPowerCap   |==============                  |
     714.404      885     778.1       43    SwPowerCap   |==============                  |
     765.348      885     778.1       43    SwPowerCap   |==============                  |
     816.167      885     868.8       43    SwPowerCap   |==============                  |
     867.080      885     868.8       43    SwPowerCap   |==============                  |
     917.904      787     941.5       44    SwPowerCap   |=============                   |
     968.799      787     941.5       44    SwPowerCap   |=============                   |
    1019.680      892    1014.2       43    SwPowerCap   |===============                 |
    1070.533      892    1014.2       43    SwPowerCap   |===============                 |
    1121.435      892    1005.1       44    SwPowerCap   |===============                 |
    1172.168      892    1005.1       44    SwPowerCap   |===============                 |
    1223.053      870    1000.1       44    SwPowerCap   |==============                  |
    1273.930      870    1000.1       44    SwPowerCap   |==============                  |
    1328.781      892     995.5       44    SwPowerCap   |===============                 |
    1380.674      892     995.5       44    SwPowerCap   |===============                 |
    1434.591      810     992.9       45    SwPowerCap   |=============                   |
    1485.456      810     992.9       45    SwPowerCap   |=============                   |
    1536.316      930     987.6       44    SwPowerCap   |===============                 |
    1587.158      930     987.6       44    SwPowerCap   |===============                 |
    1637.979      855     994.0       45    SwPowerCap   |==============                  |
    1688.760      855     994.0       45    SwPowerCap   |==============                  |
    1739.630      840     991.3       45    SwPowerCap   |==============                  |
    1797.540      840     991.3       45    SwPowerCap   |==============                  |
    1848.274      922     992.5       45    SwPowerCap   |===============                 |
    1899.263      922     992.5       45    SwPowerCap   |===============                 |
    1950.009      870     993.6       46    SwPowerCap   |==============                  |
    2001.014      870     993.6       46    SwPowerCap   |==============                  |
    2051.745      847     992.7       45    SwPowerCap   |==============                  |
    2102.717      847     992.7       45    SwPowerCap   |==============                  |
    2153.467      847     991.8       45    SwPowerCap   |==============                  |
    2204.365      847     991.8       45    SwPowerCap   |==============                  |
    2255.128      922     993.3       45    SwPowerCap   |===============                 |
    2307.003      967     993.3       45    SwPowerCap   |================                |
    2357.720      967     993.4       46    SwPowerCap   |================                |
    2408.531      967     993.4       46    SwPowerCap   |================                |
    2459.326      967     996.1       47    SwPowerCap   |================                |
    2510.138      892     997.6       47    SwPowerCap   |===============                 |
    2560.901      892     997.6       46    SwPowerCap   |===============                 |
    2611.661      892     996.3       46    SwPowerCap   |===============                 |
    2662.424      892     996.3       46    SwPowerCap   |===============                 |
    2713.299      847     995.9       46    SwPowerCap   |==============                  |
    2764.128      847     995.9       46    SwPowerCap   |==============                  |
    2815.875      847     996.9       46    SwPowerCap   |==============                  |
    2866.609      847     996.9       46    SwPowerCap   |==============                  |
    2917.258      937     990.6       45    SwPowerCap   |===============                 |
    2968.033      937     990.6       45    SwPowerCap   |===============                 |
    3018.811      915     996.5       47    SwPowerCap   |===============                 |
    3069.493      915     996.5       47    SwPowerCap   |===============                 |
    3120.216      727     987.1       47    SwPowerCap   |============                    |
    3170.871      727     987.1       47    SwPowerCap   |============                    |
    3221.623     1087     991.6       46    SwPowerCap   |==================              |
    3279.454     1087     991.6       46    SwPowerCap   |==================              |
    3331.354      877     991.3       47    SwPowerCap   |==============                  |
    3383.246      877     991.3       47    SwPowerCap   |==============                  |
    3434.059      847     987.1       46    SwPowerCap   |==============                  |
    3484.915      847     987.1       46    SwPowerCap   |==============                  |
    3535.755      847     985.2       46    SwPowerCap   |==============                  |
    3586.607      847     985.2       46    SwPowerCap   |==============                  |
    3637.438      892     984.6       47    SwPowerCap   |===============                 |
    3688.283      892     984.6       47    SwPowerCap   |===============                 |
    3739.185      907     985.6       46    SwPowerCap   |===============                 |
    3790.053      907     985.6       46    SwPowerCap   |===============                 |
    3840.779      847     984.1       46    SwPowerCap   |==============                  |
    3891.621      847     984.1       46    SwPowerCap   |==============                  |
    3942.418      915     989.0       47    SwPowerCap   |===============                 |
    3993.255      915     989.0       47    SwPowerCap   |===============                 |
    4044.092      937     982.1       47    SwPowerCap   |===============                 |
    4094.868      937     982.1       47    SwPowerCap   |===============                 |
    4145.661      840     991.0       47    SwPowerCap   |==============                  |
    4196.399      840     991.0       47    SwPowerCap   |==============                  |
    4247.246      877     983.3       47    SwPowerCap   |==============                  |
    4297.994      877     983.3       47    SwPowerCap   |==============                  |
    4348.848      930     984.9       47    SwPowerCap   |===============                 |
    4399.680      930     984.9       47    SwPowerCap   |===============                 |
    4450.540      975     983.9       47    SwPowerCap   |================                |
    4501.402      975     983.9       47    SwPowerCap   |================                |
    4552.269      922     988.6       48    SwPowerCap   |===============                 |
    4603.142      922     988.6       48    SwPowerCap   |===============                 |
    4653.910      885     991.7       48    SwPowerCap   |==============                  |
    4704.764      885     991.7       48    SwPowerCap   |==============                  |
    4755.516      877     991.2       47    SwPowerCap   |==============                  |
    4806.322      877     991.2       47    SwPowerCap   |==============                  |
    4857.031      885     991.5       47    SwPowerCap   |==============                  |
    4907.902      885     991.5       47    SwPowerCap   |==============                  |
    4958.539      832     989.1       47    SwPowerCap   |==============                  |
    5009.467      922     989.1       47    SwPowerCap   |===============                 |
    5060.157      922     988.1       47    SwPowerCap   |===============                 |
    5111.042      975     988.1       47    SwPowerCap   |================                |
    5161.740      975     987.5       47    SwPowerCap   |================                |
    5212.547     1050     994.8       47    SwPowerCap   |=================               |
    5269.359     1050     994.8       48    SwPowerCap   |=================               |
    5322.283      847     995.1       48    SwPowerCap   |==============                  |
    5373.030      847     995.1       48    SwPowerCap   |==============                  |
    5424.016      787     998.4       47    SwPowerCap   |=============                   |
    5474.755      787     998.4       47    SwPowerCap   |=============                   |
    5525.658      922     992.6       47    SwPowerCap   |===============                 |
Average Runtime: 66299 us
Average Throughput: 1061.39 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 5462.536 ms (107 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5431 J (avg 994.3 W over window)
SM Clock: avg 948.7 MHz sd 205.6 MHz min 735 MHz max 1965 MHz
Power: avg 916.6 W min 220.979 W max 1021.46 W
Temp: avg 61.7 C min 48 C max 65 C
Throttle: SwPowerCap

Trace (107 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.147     1965     221.0       48          none   |================================|
      50.969     1965     221.0       48          none   |================================|
     101.656     1965     270.8       48          none   |================================|
     152.491     1965     270.8       48          none   |================================|
     204.234      967     357.8       57    SwPowerCap   |================                |
     255.190      967     357.8       57    SwPowerCap   |================                |
     305.863     1020     457.1       57    SwPowerCap   |=================               |
     356.799      975     457.1       57    SwPowerCap   |================                |
     407.472      975     541.4       58    SwPowerCap   |================                |
     458.400      952     541.4       58    SwPowerCap   |================                |
     509.056      952     626.8       59    SwPowerCap   |================                |
     560.031      945     626.8       59    SwPowerCap   |===============                 |
     610.675      945     696.5       59    SwPowerCap   |===============                 |
     661.655      892     777.6       60    SwPowerCap   |===============                 |
     712.414      892     777.6       60    SwPowerCap   |===============                 |
     763.351      862     848.8       60    SwPowerCap   |==============                  |
     814.018      862     848.8       60    SwPowerCap   |==============                  |
     864.965      930     921.4       60    SwPowerCap   |===============                 |
     915.616      930     921.4       60    SwPowerCap   |===============                 |
     966.466      892    1007.5       61    SwPowerCap   |===============                 |
    1017.187      892    1007.5       61    SwPowerCap   |===============                 |
    1069.979      922    1021.5       60    SwPowerCap   |===============                 |
    1130.871      922    1021.5       60    SwPowerCap   |===============                 |
    1181.838      900    1010.6       61    SwPowerCap   |===============                 |
    1234.610      900    1010.6       61    SwPowerCap   |===============                 |
    1285.670      817    1003.6       61    SwPowerCap   |=============                   |
    1336.465      817    1003.6       61    SwPowerCap   |=============                   |
    1387.502      937     995.1       61    SwPowerCap   |===============                 |
    1438.278      937     995.1       61    SwPowerCap   |===============                 |
    1488.324      945     985.1       62    SwPowerCap   |===============                 |
    1539.110      945     985.1       62    SwPowerCap   |===============                 |
    1589.140      930     995.4       62    SwPowerCap   |===============                 |
    1639.907      930     995.4       62    SwPowerCap   |===============                 |
    1690.908      922     991.1       62    SwPowerCap   |===============                 |
    1741.849      922     991.1       62    SwPowerCap   |===============                 |
    1792.887      937     992.3       62    SwPowerCap   |===============                 |
    1843.652      937     992.3       62    SwPowerCap   |===============                 |
    1894.751      945     992.6       62    SwPowerCap   |===============                 |
    1945.525      945     992.6       62    SwPowerCap   |===============                 |
    1996.399      840     991.4       62    SwPowerCap   |==============                  |
    2047.171      840     991.4       62    SwPowerCap   |==============                  |
    2097.952      877     994.0       62    SwPowerCap   |==============                  |
    2148.717      877     994.0       62    SwPowerCap   |==============                  |
    2200.630      840     990.7       62    SwPowerCap   |==============                  |
    2251.405      840     990.7       62    SwPowerCap   |==============                  |
    2302.401      997     987.2       62    SwPowerCap   |================                |
    2353.159      997     987.2       62    SwPowerCap   |================                |
    2404.187      735     985.4       63    SwPowerCap   |============                    |
    2454.952      735     985.4       63    SwPowerCap   |============                    |
    2506.012      847     988.2       61    SwPowerCap   |==============                  |
    2556.788      847     988.2       61    SwPowerCap   |==============                  |
    2607.841      885     986.0       62    SwPowerCap   |==============                  |
    2658.612      885     986.0       62    SwPowerCap   |==============                  |
    2708.662      915     986.3       62    SwPowerCap   |===============                 |
    2759.398      877     986.3       62    SwPowerCap   |==============                  |
    2810.362      877     985.6       63    SwPowerCap   |==============                  |
    2861.152      922     985.6       63    SwPowerCap   |===============                 |
    2912.066      922     985.5       63    SwPowerCap   |===============                 |
    2962.871      855     985.5       63    SwPowerCap   |==============                  |
    3013.731      855     987.6       63    SwPowerCap   |==============                  |
    3064.521      900     987.5       63    SwPowerCap   |===============                 |
    3117.286      900     987.5       63    SwPowerCap   |===============                 |
    3168.120      862     988.8       63    SwPowerCap   |==============                  |
    3218.970      862     988.8       63    SwPowerCap   |==============                  |
    3269.891      862     990.7       63    SwPowerCap   |==============                  |
    3320.772      862     990.7       63    SwPowerCap   |==============                  |
    3371.653      915     993.6       63    SwPowerCap   |===============                 |
    3422.548      915     993.6       63    SwPowerCap   |===============                 |
    3473.457      945     994.4       63    SwPowerCap   |===============                 |
    3524.367      945     994.4       63    SwPowerCap   |===============                 |
    3575.282      892     994.2       63    SwPowerCap   |===============                 |
    3626.178      892     994.2       63    SwPowerCap   |===============                 |
    3677.039      937     991.8       63    SwPowerCap   |===============                 |
    3727.969      937     991.8       63    SwPowerCap   |===============                 |
    3778.955      892     989.9       64    SwPowerCap   |===============                 |
    3829.719      892     989.9       64    SwPowerCap   |===============                 |
    3879.758      952     990.7       64    SwPowerCap   |================                |
    3930.520      952     990.7       64    SwPowerCap   |================                |
    3981.398      855     989.5       63    SwPowerCap   |==============                  |
    4032.190      855     989.5       63    SwPowerCap   |==============                  |
    4083.038      952     989.5       64    SwPowerCap   |================                |
    4133.839      952     989.5       64    SwPowerCap   |================                |
    4184.802      870     989.8       64    SwPowerCap   |==============                  |
    4235.578      870     989.8       64    SwPowerCap   |==============                  |
    4290.599      892     989.4       64    SwPowerCap   |===============                 |
    4341.373      892     989.4       64    SwPowerCap   |===============                 |
    4392.453      937     990.7       64    SwPowerCap   |===============                 |
    4443.220      937     990.7       64    SwPowerCap   |===============                 |
    4494.279      937     989.2       64    SwPowerCap   |===============                 |
    4545.032      937     989.2       64    SwPowerCap   |===============                 |
    4596.071      960     989.4       64    SwPowerCap   |================                |
    4646.843      960     989.4       64    SwPowerCap   |================                |
    4697.897      915     991.2       64    SwPowerCap   |===============                 |
    4748.859      915     991.2       64    SwPowerCap   |===============                 |
    4799.939      945     992.2       64    SwPowerCap   |===============                 |
    4850.714      945     992.2       64    SwPowerCap   |===============                 |
    4901.804      900     993.2       64    SwPowerCap   |===============                 |
    4952.595      900     993.2       64    SwPowerCap   |===============                 |
    5003.543      922     991.0       64    SwPowerCap   |===============                 |
    5054.316      922     991.0       64    SwPowerCap   |===============                 |
    5105.147      930     995.2       64    SwPowerCap   |===============                 |
    5155.917      930     995.2       64    SwPowerCap   |===============                 |
    5206.864      952     994.4       64    SwPowerCap   |================                |
    5257.670      952     994.4       64    SwPowerCap   |================                |
    5308.731      930     996.0       64    SwPowerCap   |===============                 |
    5359.520      930     996.0       64    SwPowerCap   |===============                 |
    5410.632      922     996.4       65    SwPowerCap   |===============                 |
Average Runtime: 65659.2 us
Average Throughput: 1071.73 TFLOP/s
```

</details>

## Transformer Shapes

### 8192x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3959.730 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3881 J (avg 980.3 W over window)
SM Clock: avg 1355.3 MHz sd 101.2 MHz min 1305 MHz max 1965 MHz
Power: avg 899.6 W min 255.78 W max 1008.86 W
Temp: avg 45.3 C min 30 C max 48 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.705     1965     255.8       30          none   |================================|
      97.790     1965     255.8       30          none   |================================|
     148.944     1365     347.4       40    SwPowerCap   |======================          |
     199.450     1365     347.4       40    SwPowerCap   |======================          |
     250.621     1372     409.0       40    SwPowerCap   |======================          |
     301.134     1372     409.0       40    SwPowerCap   |======================          |
     352.276     1387     501.5       42    SwPowerCap   |=======================         |
     402.766     1387     501.5       42    SwPowerCap   |=======================         |
     453.859     1380     566.1       43    SwPowerCap   |======================          |
     504.311     1380     566.1       43    SwPowerCap   |======================          |
     554.449     1380     658.0       44    SwPowerCap   |======================          |
     605.884     1305     736.0       44    SwPowerCap   |=====================           |
     657.018     1305     736.0       44    SwPowerCap   |=====================           |
     707.213     1305     805.0       44    SwPowerCap   |=====================           |
     758.420     1305     805.0       44    SwPowerCap   |=====================           |
     809.670     1335     876.7       44    SwPowerCap   |======================          |
     859.982     1335     876.7       44    SwPowerCap   |======================          |
     911.238     1335     950.1       45    SwPowerCap   |======================          |
     962.509     1335     950.1       45    SwPowerCap   |======================          |
    1012.894     1320     994.3       45    SwPowerCap   |=====================           |
    1064.140     1320     994.3       45    SwPowerCap   |=====================           |
    1115.262     1350    1008.9       45    SwPowerCap   |======================          |
    1166.340     1350    1008.9       45    SwPowerCap   |======================          |
    1217.574     1320    1005.1       45    SwPowerCap   |=====================           |
    1268.704     1320    1005.1       45    SwPowerCap   |=====================           |
    1319.817     1335    1002.7       46    SwPowerCap   |======================          |
    1369.996     1335    1002.7       46    SwPowerCap   |======================          |
    1421.162     1342     996.7       46    SwPowerCap   |======================          |
    1471.358     1342     996.7       46    SwPowerCap   |======================          |
    1521.738     1342     993.2       46    SwPowerCap   |======================          |
    1571.961     1342     993.2       46    SwPowerCap   |======================          |
    1622.156     1342     988.9       46    SwPowerCap   |======================          |
    1673.298     1342     988.9       46    SwPowerCap   |======================          |
    1724.370     1342     992.0       46    SwPowerCap   |======================          |
    1775.439     1342     992.0       46    SwPowerCap   |======================          |
    1825.639     1342     994.9       46    SwPowerCap   |======================          |
    1875.990     1342     994.9       46    SwPowerCap   |======================          |
    1927.204     1342     995.3       46    SwPowerCap   |======================          |
    1977.430     1342     995.3       46    SwPowerCap   |======================          |
    2027.692     1342     995.0       46    SwPowerCap   |======================          |
    2078.805     1342     995.0       46    SwPowerCap   |======================          |
    2129.703     1342     995.3       46    SwPowerCap   |======================          |
    2180.895     1342     995.3       46    SwPowerCap   |======================          |
    2231.729     1342     995.0       47    SwPowerCap   |======================          |
    2282.954     1342     995.0       47    SwPowerCap   |======================          |
    2333.808     1342     994.9       47    SwPowerCap   |======================          |
    2383.967     1342     994.9       47    SwPowerCap   |======================          |
    2434.777     1342     994.6       47    SwPowerCap   |======================          |
    2485.971     1342     994.6       47    SwPowerCap   |======================          |
    2537.004     1342     994.7       47    SwPowerCap   |======================          |
    2587.409     1342     994.7       47    SwPowerCap   |======================          |
    2638.265     1335     994.2       47    SwPowerCap   |======================          |
    2688.839     1335     994.2       47    SwPowerCap   |======================          |
    2739.763     1342     993.9       47    SwPowerCap   |======================          |
    2790.305     1342     993.9       47    SwPowerCap   |======================          |
    2841.413     1335     993.8       47    SwPowerCap   |======================          |
    2892.116     1335     993.8       47    SwPowerCap   |======================          |
    2943.252     1342     994.1       47    SwPowerCap   |======================          |
    2993.719     1342     994.1       47    SwPowerCap   |======================          |
    3044.656     1342     994.3       47    SwPowerCap   |======================          |
    3095.453     1342     994.3       47    SwPowerCap   |======================          |
    3146.431     1312     993.8       47    SwPowerCap   |=====================           |
    3196.920     1312     993.8       47    SwPowerCap   |=====================           |
    3247.877     1342     993.4       47    SwPowerCap   |======================          |
    3298.234     1342     993.4       47    SwPowerCap   |======================          |
    3349.118     1335     992.7       47    SwPowerCap   |======================          |
    3400.363     1335     992.7       47    SwPowerCap   |======================          |
    3451.194     1342     993.3       47    SwPowerCap   |======================          |
    3502.447     1342     993.3       47    SwPowerCap   |======================          |
    3553.440     1342     992.9       47    SwPowerCap   |======================          |
    3603.947     1342     992.9       47    SwPowerCap   |======================          |
    3654.847     1312     993.5       47    SwPowerCap   |=====================           |
    3705.443     1312     993.5       47    SwPowerCap   |=====================           |
    3756.310     1327     993.2       47    SwPowerCap   |======================          |
    3807.040     1312     993.2       47    SwPowerCap   |=====================           |
    3857.964     1312     992.6       47    SwPowerCap   |=====================           |
    3908.266     1312     992.8       48    SwPowerCap   |=====================           |
Average Runtime: 198.798 us
Average Throughput: 1382.7 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3915.040 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3878 J (avg 990.7 W over window)
SM Clock: avg 1392.4 MHz sd 116.2 MHz min 1320 MHz max 1965 MHz
Power: avg 881.2 W min 220.077 W max 1019.41 W
Temp: avg 51.3 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.799     1965     220.1       35          none   |================================|
      58.014     1965     231.2       35          none   |================================|
     108.856     1965     231.2       35          none   |================================|
     159.383     1395     328.7       44    SwPowerCap   |=======================         |
     210.256     1395     328.7       44    SwPowerCap   |=======================         |
     260.705     1395     421.4       46    SwPowerCap   |=======================         |
     311.628     1395     421.4       46    SwPowerCap   |=======================         |
     362.059     1410     497.3       48    SwPowerCap   |=======================         |
     412.980     1410     497.3       48    SwPowerCap   |=======================         |
     463.450     1410     581.9       49    SwPowerCap   |=======================         |
     514.411     1410     581.9       49    SwPowerCap   |=======================         |
     564.854     1320     660.6       50    SwPowerCap   |=====================           |
     615.781     1320     660.6       50    SwPowerCap   |=====================           |
     666.423     1350     733.7       50    SwPowerCap   |======================          |
     717.406     1350     733.7       50    SwPowerCap   |======================          |
     767.853     1365     801.9       50    SwPowerCap   |======================          |
     819.003     1365     801.9       50    SwPowerCap   |======================          |
     869.369     1372     874.6       50    SwPowerCap   |======================          |
     920.333     1372     874.6       50    SwPowerCap   |======================          |
     970.627     1365     949.9       51    SwPowerCap   |======================          |
    1021.855     1365     949.9       51    SwPowerCap   |======================          |
    1072.212     1380    1019.4       51    SwPowerCap   |======================          |
    1123.043     1380    1019.4       51    SwPowerCap   |======================          |
    1173.626     1365    1003.1       52    SwPowerCap   |======================          |
    1224.517     1365    1003.1       52    SwPowerCap   |======================          |
    1274.852     1365     998.3       52    SwPowerCap   |======================          |
    1325.764     1365     994.5       52    SwPowerCap   |======================          |
    1376.134     1365     994.5       52    SwPowerCap   |======================          |
    1427.153     1365     988.5       52    SwPowerCap   |======================          |
    1477.653     1365     988.5       52    SwPowerCap   |======================          |
    1528.652     1365     985.7       52    SwPowerCap   |======================          |
    1579.108     1365     985.7       52    SwPowerCap   |======================          |
    1630.092     1365     988.3       52    SwPowerCap   |======================          |
    1680.493     1365     988.3       52    SwPowerCap   |======================          |
    1731.511     1365     990.4       52    SwPowerCap   |======================          |
    1781.671     1365     990.4       52    SwPowerCap   |======================          |
    1832.665     1365     990.6       53    SwPowerCap   |======================          |
    1883.807     1365     990.6       53    SwPowerCap   |======================          |
    1934.858     1365     988.7       53    SwPowerCap   |======================          |
    1984.936     1365     988.7       53    SwPowerCap   |======================          |
    2035.759     1365     987.4       53    SwPowerCap   |======================          |
    2086.910     1365     987.4       53    SwPowerCap   |======================          |
    2138.079     1365     986.3       53    SwPowerCap   |======================          |
    2189.273     1365     986.3       53    SwPowerCap   |======================          |
    2239.413     1365     986.3       53    SwPowerCap   |======================          |
    2290.465     1365     986.3       53    SwPowerCap   |======================          |
    2341.632     1365     987.0       53    SwPowerCap   |======================          |
    2392.560     1365     987.0       53    SwPowerCap   |======================          |
    2443.662     1365     987.3       53    SwPowerCap   |======================          |
    2494.818     1365     987.3       53    SwPowerCap   |======================          |
    2545.855     1365     987.5       53    SwPowerCap   |======================          |
    2596.015     1365     987.5       53    SwPowerCap   |======================          |
    2647.070     1365     987.3       53    SwPowerCap   |======================          |
    2698.136     1365     987.3       53    SwPowerCap   |======================          |
    2749.286     1365     987.1       53    SwPowerCap   |======================          |
    2800.382     1365     987.1       53    SwPowerCap   |======================          |
    2850.526     1365     987.2       53    SwPowerCap   |======================          |
    2901.467     1365     987.2       53    SwPowerCap   |======================          |
    2951.614     1372     987.7       53    SwPowerCap   |======================          |
    3002.465     1372     987.7       53    SwPowerCap   |======================          |
    3052.700     1380     988.6       53    SwPowerCap   |======================          |
    3103.681     1380     988.6       53    SwPowerCap   |======================          |
    3153.853     1365     989.6       54    SwPowerCap   |======================          |
    3204.852     1365     989.6       54    SwPowerCap   |======================          |
    3255.244     1365     990.1       54    SwPowerCap   |======================          |
    3306.245     1365     990.1       54    SwPowerCap   |======================          |
    3356.771     1372     990.0       54    SwPowerCap   |======================          |
    3407.865     1372     990.0       54    SwPowerCap   |======================          |
    3458.294     1365     989.9       54    SwPowerCap   |======================          |
    3509.349     1365     989.9       54    SwPowerCap   |======================          |
    3559.809     1372     990.0       54    SwPowerCap   |======================          |
    3610.633     1372     990.0       54    SwPowerCap   |======================          |
    3660.926     1365     990.3       54    SwPowerCap   |======================          |
    3711.814     1365     990.3       54    SwPowerCap   |======================          |
    3762.224     1372     991.2       54    SwPowerCap   |======================          |
    3813.342     1372     991.2       54    SwPowerCap   |======================          |
    3863.780     1365     991.2       54    SwPowerCap   |======================          |
Average Runtime: 195.369 us
Average Throughput: 1406.97 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3970.854 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3932 J (avg 990.2 W over window)
SM Clock: avg 1374.3 MHz sd 127.5 MHz min 1282 MHz max 1965 MHz
Power: avg 887.8 W min 214.878 W max 1012.44 W
Temp: avg 56.1 C min 39 C max 59 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.193     1965     214.9       39          none   |================================|
      58.464     1965     219.7       40          none   |================================|
     109.333     1867     219.7       40          none   |==============================  |
     160.191     1867     314.3       48          none   |==============================  |
     211.007     1335     314.3       48          none   |======================          |
     261.942     1335     398.9       51    SwPowerCap   |======================          |
     312.861     1387     480.3       52    SwPowerCap   |=======================         |
     363.819     1387     480.3       52    SwPowerCap   |=======================         |
     413.853     1387     557.1       53    SwPowerCap   |=======================         |
     464.834     1387     557.1       53    SwPowerCap   |=======================         |
     515.850     1305     659.9       54    SwPowerCap   |=====================           |
     566.832     1305     659.9       54    SwPowerCap   |=====================           |
     617.822     1282     719.1       54    SwPowerCap   |=====================           |
     668.822     1282     719.1       54    SwPowerCap   |=====================           |
     719.823     1327     793.4       55    SwPowerCap   |======================          |
     770.784     1327     793.4       55    SwPowerCap   |======================          |
     821.758     1342     866.0       55    SwPowerCap   |======================          |
     872.674     1342     866.0       55    SwPowerCap   |======================          |
     923.599     1350     954.0       56    SwPowerCap   |======================          |
     974.420     1350     954.0       56    SwPowerCap   |======================          |
    1025.347     1350    1012.4       56    SwPowerCap   |======================          |
    1076.219     1350    1012.4       56    SwPowerCap   |======================          |
    1127.062     1350     998.6       56    SwPowerCap   |======================          |
    1177.951     1350     998.6       56    SwPowerCap   |======================          |
    1228.819     1350     993.8       56    SwPowerCap   |======================          |
    1279.691     1350     993.8       56    SwPowerCap   |======================          |
    1330.647     1342     991.8       56    SwPowerCap   |======================          |
    1381.613     1342     991.8       56    SwPowerCap   |======================          |
    1432.660     1342     986.5       57    SwPowerCap   |======================          |
    1483.605     1342     986.5       57    SwPowerCap   |======================          |
    1534.547     1350     985.7       57    SwPowerCap   |======================          |
    1585.544     1350     985.7       57    SwPowerCap   |======================          |
    1636.548     1350     989.9       57    SwPowerCap   |======================          |
    1687.474     1350     989.9       57    SwPowerCap   |======================          |
    1738.396     1342     991.3       57    SwPowerCap   |======================          |
    1789.258     1342     991.3       57    SwPowerCap   |======================          |
    1840.196     1350     991.7       57    SwPowerCap   |======================          |
    1891.021     1350     991.7       57    SwPowerCap   |======================          |
    1941.938     1350     991.7       57    SwPowerCap   |======================          |
    1992.708     1350     991.7       57    SwPowerCap   |======================          |
    2043.245     1342     991.2       57    SwPowerCap   |======================          |
    2093.990     1342     991.2       57    SwPowerCap   |======================          |
    2144.954     1350     990.6       57    SwPowerCap   |======================          |
    2195.680     1350     990.6       57    SwPowerCap   |======================          |
    2246.696     1350     990.2       58    SwPowerCap   |======================          |
    2297.409     1350     990.2       58    SwPowerCap   |======================          |
    2347.575     1350     989.8       58    SwPowerCap   |======================          |
    2398.525     1350     989.8       58    SwPowerCap   |======================          |
    2448.774     1342     989.9       58    SwPowerCap   |======================          |
    2499.672     1342     989.9       58    SwPowerCap   |======================          |
    2550.034     1342     990.0       58    SwPowerCap   |======================          |
    2600.885     1342     990.0       58    SwPowerCap   |======================          |
    2651.962     1350     990.1       58    SwPowerCap   |======================          |
    2702.824     1350     990.1       58    SwPowerCap   |======================          |
    2753.879     1350     990.1       58    SwPowerCap   |======================          |
    2804.750     1350     990.1       58    SwPowerCap   |======================          |
    2855.749     1342     990.2       59    SwPowerCap   |======================          |
    2906.540     1342     990.2       59    SwPowerCap   |======================          |
    2956.753     1342     989.9       59    SwPowerCap   |======================          |
    3007.369     1342     989.9       59    SwPowerCap   |======================          |
    3057.629     1342     989.7       59    SwPowerCap   |======================          |
    3108.449     1342     989.7       59    SwPowerCap   |======================          |
    3158.645     1350     990.1       59    SwPowerCap   |======================          |
    3209.374     1342     990.1       59    SwPowerCap   |======================          |
    3262.745     1342     990.1       59    SwPowerCap   |======================          |
    3313.549     1350     990.4       59    SwPowerCap   |======================          |
    3364.590     1350     990.4       59    SwPowerCap   |======================          |
    3415.502     1350     990.8       59    SwPowerCap   |======================          |
    3465.590     1350     990.8       59    SwPowerCap   |======================          |
    3516.412     1342     990.9       59    SwPowerCap   |======================          |
    3566.471     1342     990.9       59    SwPowerCap   |======================          |
    3617.217     1350     991.4       59    SwPowerCap   |======================          |
    3667.256     1350     991.4       59    SwPowerCap   |======================          |
    3717.922     1350     991.3       59    SwPowerCap   |======================          |
    3768.075     1350     991.3       59    SwPowerCap   |======================          |
    3818.745     1342     991.3       59    SwPowerCap   |======================          |
    3868.939     1342     991.3       59    SwPowerCap   |======================          |
    3919.666     1342     991.9       59    SwPowerCap   |======================          |
Average Runtime: 197.121 us
Average Throughput: 1394.47 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3944.840 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3873 J (avg 982.0 W over window)
SM Clock: avg 1278.1 MHz sd 139.4 MHz min 1215 MHz max 1965 MHz
Power: avg 882.3 W min 203.713 W max 1009.99 W
Temp: avg 47.9 C min 32 C max 50 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.296     1965     203.7       32          none   |================================|
      52.872     1965     203.7       32          none   |================================|
     103.333     1965     247.3       32          none   |================================|
     154.203     1252     247.3       32          none   |====================            |
     204.453     1252     338.5       42    SwPowerCap   |====================            |
     255.316     1305     338.5       42    SwPowerCap   |=====================           |
     305.531     1305     417.8       43    SwPowerCap   |=====================           |
     356.382     1297     504.1       45    SwPowerCap   |=====================           |
     406.589     1297     504.1       45    SwPowerCap   |=====================           |
     457.408     1305     587.3       46    SwPowerCap   |=====================           |
     507.597     1305     587.3       46    SwPowerCap   |=====================           |
     558.409     1215     652.4       47    SwPowerCap   |====================            |
     608.600     1215     652.4       47    SwPowerCap   |====================            |
     659.375     1237     728.8       47    SwPowerCap   |====================            |
     709.693     1237     728.8       47    SwPowerCap   |====================            |
     760.515     1245     816.5       48    SwPowerCap   |====================            |
     810.760     1245     816.5       48    SwPowerCap   |====================            |
     861.643     1245     891.3       48    SwPowerCap   |====================            |
     911.848     1245     891.3       48    SwPowerCap   |====================            |
     962.667     1260     966.2       48    SwPowerCap   |=====================           |
    1013.378     1260     966.2       48    SwPowerCap   |=====================           |
    1077.618     1237    1010.0       49    SwPowerCap   |====================            |
    1128.586     1237    1010.0       49    SwPowerCap   |====================            |
    1179.420     1237     997.0       49    SwPowerCap   |====================            |
    1230.330     1237     997.0       49    SwPowerCap   |====================            |
    1281.216     1237     994.3       49    SwPowerCap   |====================            |
    1332.141     1237     994.3       49    SwPowerCap   |====================            |
    1383.129     1237     990.1       49    SwPowerCap   |====================            |
    1434.086     1237     990.1       49    SwPowerCap   |====================            |
    1485.116     1245     986.9       49    SwPowerCap   |====================            |
    1536.076     1245     986.9       49    SwPowerCap   |====================            |
    1587.117     1237     990.4       49    SwPowerCap   |====================            |
    1638.056     1237     990.4       49    SwPowerCap   |====================            |
    1689.057     1252     993.3       49    SwPowerCap   |====================            |
    1740.043     1252     993.3       49    SwPowerCap   |====================            |
    1791.059     1245     993.8       49    SwPowerCap   |====================            |
    1842.142     1245     993.8       49    SwPowerCap   |====================            |
    1893.222     1237     992.9       49    SwPowerCap   |====================            |
    1944.223     1237     992.9       49    SwPowerCap   |====================            |
    1995.204     1245     991.9       49    SwPowerCap   |====================            |
    2068.124     1245     991.3       49    SwPowerCap   |====================            |
    2122.469     1245     991.3       49    SwPowerCap   |====================            |
    2172.579     1260     992.1       49    SwPowerCap   |=====================           |
    2222.684     1260     992.1       49    SwPowerCap   |=====================           |
    2273.320     1252     992.9       50    SwPowerCap   |====================            |
    2323.700     1252     992.9       50    SwPowerCap   |====================            |
    2374.439     1245     992.5       50    SwPowerCap   |====================            |
    2424.547     1245     992.5       50    SwPowerCap   |====================            |
    2475.204     1252     992.5       50    SwPowerCap   |====================            |
    2525.359     1252     992.5       50    SwPowerCap   |====================            |
    2576.113     1245     992.8       50    SwPowerCap   |====================            |
    2626.209     1245     992.8       50    SwPowerCap   |====================            |
    2677.092     1245     992.4       50    SwPowerCap   |====================            |
    2727.254     1245     992.4       50    SwPowerCap   |====================            |
    2777.948     1245     993.1       50    SwPowerCap   |====================            |
    2829.052     1245     993.1       50    SwPowerCap   |====================            |
    2879.943     1245     993.9       50    SwPowerCap   |====================            |
    2930.220     1245     993.9       50    SwPowerCap   |====================            |
    2981.056     1252     994.4       50    SwPowerCap   |====================            |
    3031.779     1252     994.4       50    SwPowerCap   |====================            |
    3082.699     1252     994.6       50    SwPowerCap   |====================            |
    3133.497     1252     994.6       50    SwPowerCap   |====================            |
    3184.278     1245     994.3       50    SwPowerCap   |====================            |
    3235.333     1245     994.3       50    SwPowerCap   |====================            |
    3286.135     1252     994.5       50    SwPowerCap   |====================            |
    3337.194     1252     994.5       50    SwPowerCap   |====================            |
    3387.556     1260     993.6       50    SwPowerCap   |=====================           |
    3438.675     1260     993.6       50    SwPowerCap   |=====================           |
    3489.457     1252     993.6       50    SwPowerCap   |====================            |
    3539.693     1252     993.6       50    SwPowerCap   |====================            |
    3590.479     1245     993.9       50    SwPowerCap   |====================            |
    3640.692     1245     993.9       50    SwPowerCap   |====================            |
    3691.532     1252     994.5       50    SwPowerCap   |====================            |
    3741.753     1252     994.5       50    SwPowerCap   |====================            |
    3792.626     1245     994.4       50    SwPowerCap   |====================            |
    3842.695     1245     994.4       50    SwPowerCap   |====================            |
    3893.528     1245     994.5       50    SwPowerCap   |====================            |
Average Runtime: 195.872 us
Average Throughput: 1403.35 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3919.850 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3846 J (avg 981.4 W over window)
SM Clock: avg 1388.9 MHz sd 119.9 MHz min 1282 MHz max 1965 MHz
Power: avg 886.3 W min 231.248 W max 1024.53 W
Temp: avg 51.4 C min 36 C max 53 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.514     1965     231.2       36          none   |================================|
      64.987     1965     262.0       43          none   |================================|
     115.168     1965     262.0       43          none   |================================|
     166.239     1522     345.8       48          none   |=========================       |
     216.589     1522     345.8       48          none   |=========================       |
     267.640     1365     435.8       48    SwPowerCap   |======================          |
     317.996     1365     435.8       48    SwPowerCap   |======================          |
     368.939     1387     515.5       50    SwPowerCap   |=======================         |
     419.139     1387     515.5       50    SwPowerCap   |=======================         |
     470.011     1395     610.0       51    SwPowerCap   |=======================         |
     520.218     1395     610.0       51    SwPowerCap   |=======================         |
     571.149     1282     680.8       50    SwPowerCap   |=====================           |
     621.430     1282     680.8       50    SwPowerCap   |=====================           |
     672.372     1357     749.9       51    SwPowerCap   |======================          |
     722.723     1357     749.9       51    SwPowerCap   |======================          |
     773.664     1365     823.8       51    SwPowerCap   |======================          |
     824.301     1365     823.8       51    SwPowerCap   |======================          |
     875.382     1365     897.4       51    SwPowerCap   |======================          |
     926.076     1365     897.4       51    SwPowerCap   |======================          |
     977.095     1372     970.7       51    SwPowerCap   |======================          |
    1027.862     1365     970.7       51    SwPowerCap   |======================          |
    1078.843     1365    1024.5       52    SwPowerCap   |======================          |
    1129.418     1365    1001.9       52    SwPowerCap   |======================          |
    1180.537     1365    1001.9       52    SwPowerCap   |======================          |
    1231.137     1350     991.2       52    SwPowerCap   |======================          |
    1282.214     1350     991.2       52    SwPowerCap   |======================          |
    1332.682     1350     989.1       52    SwPowerCap   |======================          |
    1383.638     1350     989.1       52    SwPowerCap   |======================          |
    1434.022     1365     983.6       52    SwPowerCap   |======================          |
    1484.866     1365     983.6       52    SwPowerCap   |======================          |
    1536.059     1372     983.6       52    SwPowerCap   |======================          |
    1586.912     1372     983.6       52    SwPowerCap   |======================          |
    1638.048     1372     989.4       52    SwPowerCap   |======================          |
    1688.849     1372     989.4       52    SwPowerCap   |======================          |
    1739.953     1350     989.9       52    SwPowerCap   |======================          |
    1790.897     1350     989.9       52    SwPowerCap   |======================          |
    1840.998     1350     989.3       52    SwPowerCap   |======================          |
    1891.906     1350     989.3       52    SwPowerCap   |======================          |
    1942.101     1350     988.4       52    SwPowerCap   |======================          |
    1993.069     1350     988.4       52    SwPowerCap   |======================          |
    2043.287     1365     987.6       52    SwPowerCap   |======================          |
    2094.423     1365     987.6       52    SwPowerCap   |======================          |
    2144.531     1357     987.9       52    SwPowerCap   |======================          |
    2194.731     1357     987.9       52    SwPowerCap   |======================          |
    2245.881     1365     987.6       52    SwPowerCap   |======================          |
    2296.122     1365     987.6       52    SwPowerCap   |======================          |
    2346.424     1372     988.8       52    SwPowerCap   |======================          |
    2396.667     1372     988.8       52    SwPowerCap   |======================          |
    2446.964     1350     990.3       52    SwPowerCap   |======================          |
    2497.154     1350     990.3       52    SwPowerCap   |======================          |
    2548.351     1365     989.5       52    SwPowerCap   |======================          |
    2598.552     1365     989.5       52    SwPowerCap   |======================          |
    2649.715     1365     990.1       52    SwPowerCap   |======================          |
    2700.909     1365     990.1       52    SwPowerCap   |======================          |
    2751.990     1372     988.5       52    SwPowerCap   |======================          |
    2803.158     1372     988.5       52    SwPowerCap   |======================          |
    2854.291     1350     988.8       52    SwPowerCap   |======================          |
    2905.417     1350     988.8       52    SwPowerCap   |======================          |
    2955.590     1365     989.5       53    SwPowerCap   |======================          |
    3006.059     1365     989.5       53    SwPowerCap   |======================          |
    3056.425     1365     989.6       53    SwPowerCap   |======================          |
    3106.737     1365     989.6       53    SwPowerCap   |======================          |
    3156.894     1365     988.6       53    SwPowerCap   |======================          |
    3207.201     1365     988.6       53    SwPowerCap   |======================          |
    3257.350     1372     988.9       53    SwPowerCap   |======================          |
    3307.584     1372     988.9       53    SwPowerCap   |======================          |
    3357.722     1365     988.5       53    SwPowerCap   |======================          |
    3408.838     1365     988.5       53    SwPowerCap   |======================          |
    3460.084     1372     988.8       53    SwPowerCap   |======================          |
    3511.191     1372     988.8       53    SwPowerCap   |======================          |
    3561.377     1357     990.4       53    SwPowerCap   |======================          |
    3612.585     1357     990.4       53    SwPowerCap   |======================          |
    3663.750     1357     988.7       53    SwPowerCap   |======================          |
    3714.955     1357     988.7       53    SwPowerCap   |======================          |
    3766.003     1350     989.2       53    SwPowerCap   |======================          |
    3817.162     1350     989.2       53    SwPowerCap   |======================          |
    3868.226     1365     988.6       53    SwPowerCap   |======================          |
Average Runtime: 196.524 us
Average Throughput: 1398.7 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3958.325 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3865 J (avg 976.6 W over window)
SM Clock: avg 1369.7 MHz sd 120.7 MHz min 1320 MHz max 1965 MHz
Power: avg 880.2 W min 210.177 W max 1008.97 W
Temp: avg 46.2 C min 31 C max 49 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.291     1965     210.2       31          none   |================================|
      55.249     1965     226.4       31          none   |================================|
     106.321     1965     226.4       31          none   |================================|
     157.405     1455     330.5       40    SwPowerCap   |========================        |
     208.430     1455     330.5       40    SwPowerCap   |========================        |
     259.471     1372     413.1       42    SwPowerCap   |======================          |
     309.640     1372     413.1       42    SwPowerCap   |======================          |
     360.711     1365     491.6       43    SwPowerCap   |======================          |
     410.819     1365     491.6       43    SwPowerCap   |======================          |
     460.914     1365     576.7       44    SwPowerCap   |======================          |
     511.998     1365     576.7       44    SwPowerCap   |======================          |
     562.084     1320     654.2       44    SwPowerCap   |=====================           |
     612.179     1320     654.2       44    SwPowerCap   |=====================           |
     663.194     1320     733.8       45    SwPowerCap   |=====================           |
     714.198     1320     733.8       45    SwPowerCap   |=====================           |
     765.129     1342     804.5       45    SwPowerCap   |======================          |
     816.101     1342     804.5       45    SwPowerCap   |======================          |
     867.058     1342     877.5       46    SwPowerCap   |======================          |
     918.041     1342     877.5       46    SwPowerCap   |======================          |
     969.007     1342     950.3       46    SwPowerCap   |======================          |
    1019.194     1342     950.3       46    SwPowerCap   |======================          |
    1070.221     1342    1009.0       46    SwPowerCap   |======================          |
    1121.263     1342    1009.0       46    SwPowerCap   |======================          |
    1172.239     1342     999.4       46    SwPowerCap   |======================          |
    1223.289     1342     999.4       46    SwPowerCap   |======================          |
    1274.325     1342     990.7       46    SwPowerCap   |======================          |
    1324.401     1342     990.7       46    SwPowerCap   |======================          |
    1375.437     1342     987.4       47    SwPowerCap   |======================          |
    1426.403     1342     983.5       47    SwPowerCap   |======================          |
    1477.353     1342     983.5       47    SwPowerCap   |======================          |
    1528.441     1342     984.3       47    SwPowerCap   |======================          |
    1579.283     1342     984.3       47    SwPowerCap   |======================          |
    1630.217     1342     986.2       47    SwPowerCap   |======================          |
    1680.989     1342     986.2       47    SwPowerCap   |======================          |
    1731.989     1342     986.8       47    SwPowerCap   |======================          |
    1782.767     1342     986.8       47    SwPowerCap   |======================          |
    1833.809     1342     987.2       47    SwPowerCap   |======================          |
    1884.498     1342     987.2       47    SwPowerCap   |======================          |
    1934.647     1342     987.3       47    SwPowerCap   |======================          |
    1985.453     1342     987.3       47    SwPowerCap   |======================          |
    2036.178     1342     987.7       47    SwPowerCap   |======================          |
    2087.068     1342     987.7       47    SwPowerCap   |======================          |
    2137.339     1342     988.1       48    SwPowerCap   |======================          |
    2188.169     1342     988.1       48    SwPowerCap   |======================          |
    2238.418     1342     987.9       48    SwPowerCap   |======================          |
    2289.311     1342     987.9       48    SwPowerCap   |======================          |
    2339.507     1342     987.7       48    SwPowerCap   |======================          |
    2390.406     1342     987.7       48    SwPowerCap   |======================          |
    2440.630     1342     987.9       48    SwPowerCap   |======================          |
    2491.593     1342     987.9       48    SwPowerCap   |======================          |
    2541.998     1342     987.8       48    SwPowerCap   |======================          |
    2592.902     1342     987.8       48    SwPowerCap   |======================          |
    2643.301     1342     987.6       48    SwPowerCap   |======================          |
    2694.153     1342     987.6       48    SwPowerCap   |======================          |
    2744.351     1342     987.4       48    SwPowerCap   |======================          |
    2795.140     1342     987.4       48    SwPowerCap   |======================          |
    2845.234     1342     987.0       48    SwPowerCap   |======================          |
    2896.030     1342     987.0       48    SwPowerCap   |======================          |
    2947.088     1342     987.1       48    SwPowerCap   |======================          |
    2997.849     1342     987.1       48    SwPowerCap   |======================          |
    3048.722     1342     987.0       48    SwPowerCap   |======================          |
    3099.495     1342     987.0       48    SwPowerCap   |======================          |
    3149.594     1342     986.6       48    SwPowerCap   |======================          |
    3200.355     1342     986.6       48    SwPowerCap   |======================          |
    3250.488     1342     986.6       48    SwPowerCap   |======================          |
    3301.302     1342     986.6       48    SwPowerCap   |======================          |
    3351.623     1342     986.7       48    SwPowerCap   |======================          |
    3402.564     1342     986.7       48    SwPowerCap   |======================          |
    3452.938     1342     986.7       48    SwPowerCap   |======================          |
    3503.848     1342     986.7       48    SwPowerCap   |======================          |
    3554.057     1342     986.8       49    SwPowerCap   |======================          |
    3604.921     1342     986.8       49    SwPowerCap   |======================          |
    3655.021     1342     986.7       49    SwPowerCap   |======================          |
    3705.887     1342     986.7       49    SwPowerCap   |======================          |
    3755.980     1342     986.8       49    SwPowerCap   |======================          |
    3806.891     1342     986.8       49    SwPowerCap   |======================          |
    3857.012     1342     987.1       49    SwPowerCap   |======================          |
    3907.868     1342     987.1       49    SwPowerCap   |======================          |
Average Runtime: 198.442 us
Average Throughput: 1385.18 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3945.464 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3919 J (avg 993.3 W over window)
SM Clock: avg 1386.3 MHz sd 120.1 MHz min 1312 MHz max 1965 MHz
Power: avg 885.0 W min 234.664 W max 999.444 W
Temp: avg 50.8 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.413     1965     234.7       35          none   |================================|
      66.652     1965     234.7       35          none   |================================|
     117.787     1815     315.6       35          none   |==============================  |
     168.878     1815     315.6       35          none   |==============================  |
     219.883     1387     403.3       45    SwPowerCap   |=======================         |
     270.931     1387     403.3       45    SwPowerCap   |=======================         |
     321.955     1402     480.8       47    SwPowerCap   |=======================         |
     372.995     1402     480.8       47    SwPowerCap   |=======================         |
     424.037     1402     560.5       48    SwPowerCap   |=======================         |
     475.043     1402     560.5       48    SwPowerCap   |=======================         |
     526.091     1312     630.8       49    SwPowerCap   |=====================           |
     577.204     1312     630.8       49    SwPowerCap   |=====================           |
     628.213     1350     704.3       49    SwPowerCap   |======================          |
     679.341     1350     704.3       49    SwPowerCap   |======================          |
     731.227     1342     775.9       50    SwPowerCap   |======================          |
     781.484     1342     775.9       50    SwPowerCap   |======================          |
     832.381     1357     849.3       50    SwPowerCap   |======================          |
     882.617     1357     849.3       50    SwPowerCap   |======================          |
     933.455     1365     923.5       51    SwPowerCap   |======================          |
     983.635     1365     923.5       51    SwPowerCap   |======================          |
    1034.701     1365     998.3       51    SwPowerCap   |======================          |
    1084.863     1365     998.3       51    SwPowerCap   |======================          |
    1135.726     1365     999.4       51    SwPowerCap   |======================          |
    1185.953     1365     999.4       51    SwPowerCap   |======================          |
    1236.780     1365     995.6       51    SwPowerCap   |======================          |
    1287.078     1365     991.9       51    SwPowerCap   |======================          |
    1349.414     1365     991.9       51    SwPowerCap   |======================          |
    1399.797     1357     986.5       51    SwPowerCap   |======================          |
    1450.580     1357     986.5       51    SwPowerCap   |======================          |
    1500.909     1357     987.3       52    SwPowerCap   |======================          |
    1551.690     1357     987.3       52    SwPowerCap   |======================          |
    1602.823     1365     990.2       52    SwPowerCap   |======================          |
    1653.610     1365     990.2       52    SwPowerCap   |======================          |
    1704.626     1357     991.5       52    SwPowerCap   |======================          |
    1755.391     1357     991.5       52    SwPowerCap   |======================          |
    1806.336     1365     991.5       52    SwPowerCap   |======================          |
    1857.239     1365     991.5       52    SwPowerCap   |======================          |
    1908.180     1342     991.0       52    SwPowerCap   |======================          |
    1959.101     1342     991.0       52    SwPowerCap   |======================          |
    2010.254     1357     989.4       52    SwPowerCap   |======================          |
    2061.273     1357     989.4       52    SwPowerCap   |======================          |
    2112.300     1365     987.7       52    SwPowerCap   |======================          |
    2162.438     1365     987.7       52    SwPowerCap   |======================          |
    2212.604     1365     987.7       53    SwPowerCap   |======================          |
    2263.745     1365     987.7       53    SwPowerCap   |======================          |
    2314.857     1365     986.9       53    SwPowerCap   |======================          |
    2365.951     1365     986.9       53    SwPowerCap   |======================          |
    2416.939     1342     988.6       53    SwPowerCap   |======================          |
    2468.078     1342     988.6       53    SwPowerCap   |======================          |
    2518.212     1357     987.4       53    SwPowerCap   |======================          |
    2569.411     1357     987.4       53    SwPowerCap   |======================          |
    2619.655     1357     986.3       53    SwPowerCap   |======================          |
    2669.945     1357     986.3       53    SwPowerCap   |======================          |
    2721.116     1357     986.0       53    SwPowerCap   |======================          |
    2772.206     1357     986.0       53    SwPowerCap   |======================          |
    2823.339     1342     986.3       53    SwPowerCap   |======================          |
    2874.381     1342     986.3       53    SwPowerCap   |======================          |
    2925.422     1365     986.5       53    SwPowerCap   |======================          |
    2976.600     1365     986.5       53    SwPowerCap   |======================          |
    3027.785     1365     988.4       53    SwPowerCap   |======================          |
    3077.946     1365     988.4       53    SwPowerCap   |======================          |
    3129.134     1342     989.3       53    SwPowerCap   |======================          |
    3179.424     1342     989.3       53    SwPowerCap   |======================          |
    3230.527     1357     987.5       53    SwPowerCap   |======================          |
    3281.474     1357     987.5       53    SwPowerCap   |======================          |
    3332.561     1357     988.1       53    SwPowerCap   |======================          |
    3383.526     1357     988.1       53    SwPowerCap   |======================          |
    3434.494     1342     987.4       53    SwPowerCap   |======================          |
    3485.537     1342     987.4       53    SwPowerCap   |======================          |
    3536.571     1357     988.3       53    SwPowerCap   |======================          |
    3587.662     1357     988.3       53    SwPowerCap   |======================          |
    3638.772     1342     988.6       53    SwPowerCap   |======================          |
    3689.942     1342     988.6       53    SwPowerCap   |======================          |
    3741.082     1365     987.8       54    SwPowerCap   |======================          |
    3792.222     1365     987.8       54    SwPowerCap   |======================          |
    3843.294     1357     988.4       54    SwPowerCap   |======================          |
    3894.393     1357     988.4       54    SwPowerCap   |======================          |
Average Runtime: 197.042 us
Average Throughput: 1395.02 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 4025.571 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3941 J (avg 979.0 W over window)
SM Clock: avg 1270.4 MHz sd 118.9 MHz min 1222 MHz max 1965 MHz
Power: avg 891.4 W min 252.825 W max 1004.37 W
Temp: avg 46.3 C min 31 C max 49 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.835     1965     252.8       31          none   |================================|
      69.681     1965     252.8       31          none   |================================|
     120.252     1432     304.1       31          none   |=======================         |
     171.211     1432     304.1       31          none   |=======================         |
     221.481     1305     383.8       41    SwPowerCap   |=====================           |
     272.438     1372     383.8       41    SwPowerCap   |======================          |
     322.737     1372     477.9       42    SwPowerCap   |======================          |
     373.766     1305     477.9       42    SwPowerCap   |=====================           |
     424.059     1305     541.2       44    SwPowerCap   |=====================           |
     474.981     1305     617.1       44    SwPowerCap   |=====================           |
     525.148     1305     617.1       44    SwPowerCap   |=====================           |
     576.160     1297     690.5       45    SwPowerCap   |=====================           |
     626.493     1297     690.5       45    SwPowerCap   |=====================           |
     677.495     1222     775.2       45    SwPowerCap   |====================            |
     727.931     1222     775.2       45    SwPowerCap   |====================            |
     778.914     1230     833.6       46    SwPowerCap   |====================            |
     829.236     1230     833.6       46    SwPowerCap   |====================            |
     880.284     1237     906.8       46    SwPowerCap   |====================            |
     930.592     1237     906.8       46    SwPowerCap   |====================            |
     981.635     1245     993.8       46    SwPowerCap   |====================            |
    1032.350     1245     993.8       46    SwPowerCap   |====================            |
    1083.354     1252    1004.4       46    SwPowerCap   |====================            |
    1134.453     1252    1004.4       46    SwPowerCap   |====================            |
    1185.514     1237     998.9       47    SwPowerCap   |====================            |
    1236.481     1237     998.9       47    SwPowerCap   |====================            |
    1286.636     1245     995.0       47    SwPowerCap   |====================            |
    1337.582     1245     995.0       47    SwPowerCap   |====================            |
    1388.623     1237     991.7       47    SwPowerCap   |====================            |
    1439.563     1237     991.7       47    SwPowerCap   |====================            |
    1490.770     1237     988.5       47    SwPowerCap   |====================            |
    1541.776     1237     988.5       47    SwPowerCap   |====================            |
    1592.007     1237     985.7       47    SwPowerCap   |====================            |
    1642.911     1237     985.7       47    SwPowerCap   |====================            |
    1693.112     1237     988.3       47    SwPowerCap   |====================            |
    1744.016     1237     988.3       47    SwPowerCap   |====================            |
    1794.178     1237     990.5       48    SwPowerCap   |====================            |
    1845.085     1237     990.5       48    SwPowerCap   |====================            |
    1895.349     1245     991.3       48    SwPowerCap   |====================            |
    1946.274     1245     991.3       48    SwPowerCap   |====================            |
    1996.605     1237     991.5       48    SwPowerCap   |====================            |
    2047.065     1237     991.5       48    SwPowerCap   |====================            |
    2097.268     1237     990.7       48    SwPowerCap   |====================            |
    2148.331     1237     990.7       48    SwPowerCap   |====================            |
    2198.611     1237     989.1       48    SwPowerCap   |====================            |
    2249.568     1237     989.1       48    SwPowerCap   |====================            |
    2299.912     1245     988.8       48    SwPowerCap   |====================            |
    2350.987     1245     988.8       48    SwPowerCap   |====================            |
    2401.335     1237     989.2       48    SwPowerCap   |====================            |
    2452.326     1237     989.2       48    SwPowerCap   |====================            |
    2503.514     1237     989.1       48    SwPowerCap   |====================            |
    2554.544     1237     989.1       48    SwPowerCap   |====================            |
    2604.776     1237     989.0       48    SwPowerCap   |====================            |
    2655.624     1237     989.0       48    SwPowerCap   |====================            |
    2706.828     1237     989.4       48    SwPowerCap   |====================            |
    2757.761     1237     989.4       48    SwPowerCap   |====================            |
    2808.047     1245     988.2       48    SwPowerCap   |====================            |
    2858.920     1245     988.2       48    SwPowerCap   |====================            |
    2909.231     1237     988.1       48    SwPowerCap   |====================            |
    2960.125     1237     988.1       48    SwPowerCap   |====================            |
    3010.505     1237     987.8       48    SwPowerCap   |====================            |
    3061.516     1237     987.8       48    SwPowerCap   |====================            |
    3111.886     1237     988.2       48    SwPowerCap   |====================            |
    3162.908     1237     988.2       48    SwPowerCap   |====================            |
    3213.261     1237     988.6       48    SwPowerCap   |====================            |
    3264.283     1237     988.6       48    SwPowerCap   |====================            |
    3314.692     1237     988.4       49    SwPowerCap   |====================            |
    3365.888     1237     988.4       49    SwPowerCap   |====================            |
    3416.338     1237     987.2       49    SwPowerCap   |====================            |
    3467.419     1237     987.2       49    SwPowerCap   |====================            |
    3517.764     1237     987.5       49    SwPowerCap   |====================            |
    3568.924     1237     987.5       49    SwPowerCap   |====================            |
    3619.328     1237     987.7       49    SwPowerCap   |====================            |
    3670.353     1237     987.7       49    SwPowerCap   |====================            |
    3720.714     1237     987.5       49    SwPowerCap   |====================            |
    3771.528     1237     987.5       49    SwPowerCap   |====================            |
    3821.828     1237     987.7       49    SwPowerCap   |====================            |
    3872.726     1237     987.7       49    SwPowerCap   |====================            |
    3923.242     1237     987.8       49    SwPowerCap   |====================            |
    3974.152     1237     987.8       49    SwPowerCap   |====================            |
Average Runtime: 201.261 us
Average Throughput: 1365.78 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3971.333 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3941 J (avg 992.4 W over window)
SM Clock: avg 1356.5 MHz sd 100.5 MHz min 1305 MHz max 1965 MHz
Power: avg 881.5 W min 220.418 W max 1004.4 W
Temp: avg 48.4 C min 33 C max 51 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.378     1965     220.4       33          none   |================================|
      66.097     1965     220.4       33          none   |================================|
     116.980     1425     297.6       41    SwPowerCap   |=======================         |
     167.248     1425     297.6       41    SwPowerCap   |=======================         |
     218.105     1357     378.9       43    SwPowerCap   |======================          |
     268.577     1357     378.9       43    SwPowerCap   |======================          |
     319.507     1380     465.1       45    SwPowerCap   |======================          |
     369.900     1380     465.1       45    SwPowerCap   |======================          |
     420.735     1372     550.7       46    SwPowerCap   |======================          |
     470.863     1372     550.7       46    SwPowerCap   |======================          |
     521.624     1305     624.1       46    SwPowerCap   |=====================           |
     572.741     1305     624.1       46    SwPowerCap   |=====================           |
     623.514     1320     698.2       47    SwPowerCap   |=====================           |
     674.568     1320     698.2       47    SwPowerCap   |=====================           |
     725.367     1327     770.4       47    SwPowerCap   |======================          |
     776.511     1327     770.4       47    SwPowerCap   |======================          |
     827.307     1335     844.4       48    SwPowerCap   |======================          |
     877.600     1335     844.4       48    SwPowerCap   |======================          |
     928.403     1335     918.3       48    SwPowerCap   |======================          |
     978.538     1335     918.3       48    SwPowerCap   |======================          |
    1029.667     1357     993.2       48    SwPowerCap   |======================          |
    1079.939     1357     993.2       48    SwPowerCap   |======================          |
    1130.750     1335    1004.4       48    SwPowerCap   |======================          |
    1180.999     1335    1004.4       48    SwPowerCap   |======================          |
    1231.938     1335     995.4       49    SwPowerCap   |======================          |
    1283.086     1335     991.3       49    SwPowerCap   |======================          |
    1334.081     1335     991.3       49    SwPowerCap   |======================          |
    1385.152     1335     986.1       49    SwPowerCap   |======================          |
    1436.100     1335     986.1       49    SwPowerCap   |======================          |
    1487.146     1335     985.5       49    SwPowerCap   |======================          |
    1538.186     1335     985.5       49    SwPowerCap   |======================          |
    1588.317     1335     987.6       49    SwPowerCap   |======================          |
    1638.420     1335     987.6       49    SwPowerCap   |======================          |
    1689.544     1335     986.6       49    SwPowerCap   |======================          |
    1740.611     1335     986.6       49    SwPowerCap   |======================          |
    1790.754     1335     986.3       49    SwPowerCap   |======================          |
    1841.778     1335     986.3       49    SwPowerCap   |======================          |
    1892.927     1335     985.8       49    SwPowerCap   |======================          |
    1944.036     1335     985.8       49    SwPowerCap   |======================          |
    1995.148     1335     984.4       49    SwPowerCap   |======================          |
    2045.371     1335     984.4       49    SwPowerCap   |======================          |
    2096.436     1357     984.5       50    SwPowerCap   |======================          |
    2147.586     1357     984.5       50    SwPowerCap   |======================          |
    2198.691     1335     984.2       50    SwPowerCap   |======================          |
    2249.808     1335     984.2       50    SwPowerCap   |======================          |
    2300.745     1335     984.2       50    SwPowerCap   |======================          |
    2351.834     1335     984.2       50    SwPowerCap   |======================          |
    2402.768     1335     983.8       50    SwPowerCap   |======================          |
    2452.924     1335     983.8       50    SwPowerCap   |======================          |
    2503.748     1335     983.4       50    SwPowerCap   |======================          |
    2554.785     1335     983.4       50    SwPowerCap   |======================          |
    2605.594     1357     983.5       50    SwPowerCap   |======================          |
    2656.760     1357     983.5       50    SwPowerCap   |======================          |
    2707.596     1335     985.0       50    SwPowerCap   |======================          |
    2757.811     1335     985.0       50    SwPowerCap   |======================          |
    2808.553     1335     985.3       50    SwPowerCap   |======================          |
    2858.848     1335     985.3       50    SwPowerCap   |======================          |
    2909.633     1335     985.5       50    SwPowerCap   |======================          |
    2959.840     1335     985.5       50    SwPowerCap   |======================          |
    3010.533     1335     985.5       50    SwPowerCap   |======================          |
    3060.860     1335     985.5       50    SwPowerCap   |======================          |
    3111.679     1335     985.3       50    SwPowerCap   |======================          |
    3161.881     1335     985.3       50    SwPowerCap   |======================          |
    3212.756     1335     985.4       50    SwPowerCap   |======================          |
    3263.009     1335     985.4       50    SwPowerCap   |======================          |
    3313.894     1335     985.1       50    SwPowerCap   |======================          |
    3364.073     1335     985.1       50    SwPowerCap   |======================          |
    3415.023     1335     986.4       51    SwPowerCap   |======================          |
    3465.372     1335     986.4       51    SwPowerCap   |======================          |
    3516.245     1335     986.4       51    SwPowerCap   |======================          |
    3566.579     1335     986.4       51    SwPowerCap   |======================          |
    3617.457     1335     986.5       51    SwPowerCap   |======================          |
    3667.823     1335     986.5       51    SwPowerCap   |======================          |
    3718.633     1335     985.0       51    SwPowerCap   |======================          |
    3768.781     1335     985.0       51    SwPowerCap   |======================          |
    3819.501     1335     984.9       51    SwPowerCap   |======================          |
    3869.878     1335     984.9       51    SwPowerCap   |======================          |
    3920.682     1335     985.1       51    SwPowerCap   |======================          |
Average Runtime: 199.468 us
Average Throughput: 1378.06 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3994.907 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3941 J (avg 986.6 W over window)
SM Clock: avg 1363.1 MHz sd 69.9 MHz min 1297 MHz max 1965 MHz
Power: avg 887.1 W min 226.512 W max 1001.31 W
Temp: avg 57.1 C min 41 C max 59 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.332     1965     226.5       41          none   |================================|
      69.234     1365     271.3       50          none   |======================          |
     120.184     1365     271.3       50          none   |======================          |
     171.233     1387     356.6       52    SwPowerCap   |=======================         |
     222.143     1387     356.6       52    SwPowerCap   |=======================         |
     273.206     1372     435.4       53    SwPowerCap   |======================          |
     324.204     1372     435.4       53    SwPowerCap   |======================          |
     375.244     1387     524.6       55    SwPowerCap   |=======================         |
     426.355     1387     524.6       55    SwPowerCap   |=======================         |
     477.290     1342     602.5       55    SwPowerCap   |======================          |
     528.387     1342     602.5       55    SwPowerCap   |======================          |
     579.342     1297     673.7       55    SwPowerCap   |=====================           |
     630.409     1297     673.7       55    SwPowerCap   |=====================           |
     681.370     1335     745.5       56    SwPowerCap   |======================          |
     732.432     1335     745.5       56    SwPowerCap   |======================          |
     783.420     1342     831.9       56    SwPowerCap   |======================          |
     834.442     1342     831.9       56    SwPowerCap   |======================          |
     885.507     1342     890.7       56    SwPowerCap   |======================          |
     936.485     1342     890.7       56    SwPowerCap   |======================          |
     987.592     1357     964.9       57    SwPowerCap   |======================          |
    1037.748     1357     964.9       57    SwPowerCap   |======================          |
    1088.863     1357    1001.3       57    SwPowerCap   |======================          |
    1139.770     1357    1001.3       57    SwPowerCap   |======================          |
    1190.851     1357     996.0       57    SwPowerCap   |======================          |
    1241.841     1357     996.0       57    SwPowerCap   |======================          |
    1292.892     1357     990.5       57    SwPowerCap   |======================          |
    1343.999     1357     990.5       57    SwPowerCap   |======================          |
    1394.913     1357     985.7       57    SwPowerCap   |======================          |
    1446.088     1357     985.7       57    SwPowerCap   |======================          |
    1497.132     1357     982.4       58    SwPowerCap   |======================          |
    1548.092     1357     982.4       58    SwPowerCap   |======================          |
    1599.193     1357     985.5       58    SwPowerCap   |======================          |
    1650.191     1357     985.5       58    SwPowerCap   |======================          |
    1701.210     1357     987.1       58    SwPowerCap   |======================          |
    1752.194     1357     987.1       58    SwPowerCap   |======================          |
    1803.240     1357     988.4       58    SwPowerCap   |======================          |
    1854.205     1357     988.4       58    SwPowerCap   |======================          |
    1905.214     1350     988.4       58    SwPowerCap   |======================          |
    1956.134     1350     988.4       58    SwPowerCap   |======================          |
    2006.743     1357     988.5       58    SwPowerCap   |======================          |
    2057.806     1357     988.5       58    SwPowerCap   |======================          |
    2108.774     1357     988.6       58    SwPowerCap   |======================          |
    2159.823     1357     988.6       58    SwPowerCap   |======================          |
    2210.742     1357     988.7       58    SwPowerCap   |======================          |
    2261.724     1357     988.5       58    SwPowerCap   |======================          |
    2312.655     1357     988.5       58    SwPowerCap   |======================          |
    2363.670     1357     988.4       58    SwPowerCap   |======================          |
    2414.654     1357     988.4       58    SwPowerCap   |======================          |
    2465.800     1357     988.2       58    SwPowerCap   |======================          |
    2516.768     1357     988.2       58    SwPowerCap   |======================          |
    2567.765     1357     988.0       59    SwPowerCap   |======================          |
    2618.773     1357     988.0       59    SwPowerCap   |======================          |
    2669.730     1357     988.0       59    SwPowerCap   |======================          |
    2720.758     1357     988.0       59    SwPowerCap   |======================          |
    2771.677     1357     988.1       59    SwPowerCap   |======================          |
    2822.684     1357     988.1       59    SwPowerCap   |======================          |
    2874.455     1357     988.9       59    SwPowerCap   |======================          |
    2925.371     1357     988.9       59    SwPowerCap   |======================          |
    2976.137     1357     988.7       59    SwPowerCap   |======================          |
    3026.730     1357     988.7       59    SwPowerCap   |======================          |
    3077.580     1357     988.7       59    SwPowerCap   |======================          |
    3128.545     1357     988.7       59    SwPowerCap   |======================          |
    3179.455     1357     988.7       59    SwPowerCap   |======================          |
    3230.515     1357     988.7       59    SwPowerCap   |======================          |
    3281.535     1357     988.8       59    SwPowerCap   |======================          |
    3332.593     1357     988.8       59    SwPowerCap   |======================          |
    3383.621     1357     988.9       59    SwPowerCap   |======================          |
    3434.680     1357     988.9       59    SwPowerCap   |======================          |
    3485.655     1357     989.2       59    SwPowerCap   |======================          |
    3536.527     1357     989.2       59    SwPowerCap   |======================          |
    3587.015     1357     989.4       59    SwPowerCap   |======================          |
    3637.421     1357     989.4       59    SwPowerCap   |======================          |
    3688.444     1357     989.5       59    SwPowerCap   |======================          |
    3739.486     1357     989.5       59    SwPowerCap   |======================          |
    3790.440     1357     989.6       59    SwPowerCap   |======================          |
    3841.551     1357     989.6       59    SwPowerCap   |======================          |
    3892.534     1342     989.2       59    SwPowerCap   |======================          |
    3943.609     1342     989.2       59    SwPowerCap   |======================          |
Average Runtime: 198.036 us
Average Throughput: 1388.02 TFLOP/s
```

</details>

### 16384x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3873.715 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3839 J (avg 991.2 W over window)
SM Clock: avg 1354.1 MHz sd 146.6 MHz min 1177 MHz max 1965 MHz
Power: avg 878.3 W min 204.004 W max 1006.12 W
Temp: avg 46.8 C min 30 C max 50 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.243     1965     204.0       30          none   |================================|
      54.110     1965     204.0       30          none   |================================|
     105.004     1965     270.9       39          none   |================================|
     156.027     1965     270.9       39          none   |================================|
     206.815     1365     344.9       40          none   |======================          |
     257.774     1365     344.9       40          none   |======================          |
     308.570     1357     442.9       42    SwPowerCap   |======================          |
     359.512     1357     442.9       42    SwPowerCap   |======================          |
     410.490     1387     512.6       43    SwPowerCap   |=======================         |
     461.358     1387     512.6       43    SwPowerCap   |=======================         |
     512.363     1365     594.5       45    SwPowerCap   |======================          |
     563.214     1365     594.5       45    SwPowerCap   |======================          |
     614.293     1177     676.2       45    SwPowerCap   |===================             |
     665.192     1267     676.2       45    SwPowerCap   |=====================           |
     716.290     1267     753.1       45    SwPowerCap   |=====================           |
     767.275     1335     828.3       46    SwPowerCap   |======================          |
     818.270     1335     828.3       46    SwPowerCap   |======================          |
     869.345     1305     914.8       46    SwPowerCap   |=====================           |
     920.348     1305     914.8       46    SwPowerCap   |=====================           |
     971.322     1350     974.9       47    SwPowerCap   |======================          |
    1022.191     1350     974.9       47    SwPowerCap   |======================          |
    1073.206     1305    1006.1       47    SwPowerCap   |=====================           |
    1124.216     1305    1006.1       47    SwPowerCap   |=====================           |
    1175.167     1305     996.6       47    SwPowerCap   |=====================           |
    1225.920     1305     996.6       47    SwPowerCap   |=====================           |
    1276.877     1305     995.1       47    SwPowerCap   |=====================           |
    1327.674     1305     995.1       47    SwPowerCap   |=====================           |
    1378.678     1305     991.8       48    SwPowerCap   |=====================           |
    1429.385     1305     991.8       48    SwPowerCap   |=====================           |
    1480.439     1305     987.9       48    SwPowerCap   |=====================           |
    1531.155     1305     987.9       48    SwPowerCap   |=====================           |
    1582.198     1327     988.3       48    SwPowerCap   |======================          |
    1632.903     1327     988.3       48    SwPowerCap   |======================          |
    1683.897     1327     990.9       48    SwPowerCap   |======================          |
    1734.680     1327     990.9       48    SwPowerCap   |======================          |
    1785.587     1305     993.2       48    SwPowerCap   |=====================           |
    1836.455     1305     993.2       48    SwPowerCap   |=====================           |
    1887.438     1305     992.4       48    SwPowerCap   |=====================           |
    1938.478     1305     992.4       48    SwPowerCap   |=====================           |
    1989.376     1305     991.7       48    SwPowerCap   |=====================           |
    2039.451     1305     991.7       48    SwPowerCap   |=====================           |
    2090.318     1305     989.0       48    SwPowerCap   |=====================           |
    2141.384     1305     989.0       48    SwPowerCap   |=====================           |
    2192.263     1305     990.5       49    SwPowerCap   |=====================           |
    2243.275     1305     990.5       49    SwPowerCap   |=====================           |
    2294.192     1305     989.5       48    SwPowerCap   |=====================           |
    2345.195     1305     989.5       48    SwPowerCap   |=====================           |
    2396.149     1305     989.3       49    SwPowerCap   |=====================           |
    2447.037     1305     989.3       49    SwPowerCap   |=====================           |
    2498.006     1335     989.4       49    SwPowerCap   |======================          |
    2548.856     1335     989.4       49    SwPowerCap   |======================          |
    2599.840     1305     988.5       49    SwPowerCap   |=====================           |
    2650.667     1305     988.5       49    SwPowerCap   |=====================           |
    2701.634     1335     988.9       49    SwPowerCap   |======================          |
    2752.570     1335     988.9       49    SwPowerCap   |======================          |
    2803.509     1327     987.7       49    SwPowerCap   |======================          |
    2854.492     1327     987.7       49    SwPowerCap   |======================          |
    2905.439     1327     988.2       49    SwPowerCap   |======================          |
    2956.437     1327     988.2       49    SwPowerCap   |======================          |
    3007.269     1327     988.5       49    SwPowerCap   |======================          |
    3058.279     1327     988.5       49    SwPowerCap   |======================          |
    3109.120     1335     988.5       49    SwPowerCap   |======================          |
    3160.157     1335     988.5       49    SwPowerCap   |======================          |
    3211.067     1335     987.3       49    SwPowerCap   |======================          |
    3262.010     1335     987.3       49    SwPowerCap   |======================          |
    3312.849     1327     988.1       49    SwPowerCap   |======================          |
    3363.871     1327     988.1       49    SwPowerCap   |======================          |
    3414.826     1305     987.8       49    SwPowerCap   |=====================           |
    3465.659     1327     987.8       49    SwPowerCap   |======================          |
    3516.633     1327     987.5       49    SwPowerCap   |======================          |
    3567.516     1327     987.6       49    SwPowerCap   |======================          |
    3618.493     1327     987.6       49    SwPowerCap   |======================          |
    3669.386     1305     987.9       50    SwPowerCap   |=====================           |
    3720.387     1305     987.9       50    SwPowerCap   |=====================           |
    3771.390     1327     988.6       49    SwPowerCap   |======================          |
    3822.437     1327     988.6       49    SwPowerCap   |======================          |
Average Runtime: 388.811 us
Average Throughput: 1413.94 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3926.460 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3856 J (avg 982.2 W over window)
SM Clock: avg 1366.9 MHz sd 141.1 MHz min 1267 MHz max 1965 MHz
Power: avg 885.2 W min 239.069 W max 1001.19 W
Temp: avg 57.9 C min 42 C max 60 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.490     1965     239.1       42          none   |================================|
      55.915     1965     239.1       42          none   |================================|
     106.943     1965     303.7       49          none   |================================|
     157.986     1965     303.7       49          none   |================================|
     209.016     1342     398.3       52    SwPowerCap   |======================          |
     260.104     1342     398.3       52    SwPowerCap   |======================          |
     310.237     1372     481.9       54    SwPowerCap   |======================          |
     361.298     1372     481.9       54    SwPowerCap   |======================          |
     412.403     1380     543.8       55    SwPowerCap   |======================          |
     463.504     1380     543.8       55    SwPowerCap   |======================          |
     514.649     1380     620.9       56    SwPowerCap   |======================          |
     564.963     1380     620.9       56    SwPowerCap   |======================          |
     616.043     1267     706.0       57    SwPowerCap   |=====================           |
     667.181     1267     706.0       57    SwPowerCap   |=====================           |
     718.149     1320     764.4       57    SwPowerCap   |=====================           |
     769.214     1320     764.4       57    SwPowerCap   |=====================           |
     820.294     1335     850.8       57    SwPowerCap   |======================          |
     871.291     1335     850.8       57    SwPowerCap   |======================          |
     922.406     1327     911.5       58    SwPowerCap   |======================          |
     973.435     1327     911.5       58    SwPowerCap   |======================          |
    1023.569     1335     983.0       58    SwPowerCap   |======================          |
    1074.731     1335     983.0       58    SwPowerCap   |======================          |
    1125.903     1335    1001.2       58    SwPowerCap   |======================          |
    1177.076     1335    1001.2       58    SwPowerCap   |======================          |
    1228.140     1335     995.1       58    SwPowerCap   |======================          |
    1279.302     1335     995.1       58    SwPowerCap   |======================          |
    1330.256     1335     992.0       59    SwPowerCap   |======================          |
    1381.367     1335     992.0       59    SwPowerCap   |======================          |
    1432.437     1335     989.1       59    SwPowerCap   |======================          |
    1483.482     1335     989.1       59    SwPowerCap   |======================          |
    1533.807     1335     985.9       59    SwPowerCap   |======================          |
    1584.901     1335     985.9       59    SwPowerCap   |======================          |
    1636.030     1335     988.2       59    SwPowerCap   |======================          |
    1686.193     1335     988.2       59    SwPowerCap   |======================          |
    1736.461     1305     989.2       59    SwPowerCap   |=====================           |
    1786.635     1305     989.2       59    SwPowerCap   |=====================           |
    1837.798     1335     990.5       59    SwPowerCap   |======================          |
    1888.072     1335     990.5       59    SwPowerCap   |======================          |
    1939.185     1335     991.7       59    SwPowerCap   |======================          |
    1990.235     1335     991.7       59    SwPowerCap   |======================          |
    2040.886     1335     991.2       59    SwPowerCap   |======================          |
    2091.983     1335     991.4       59    SwPowerCap   |======================          |
    2142.122     1335     991.4       59    SwPowerCap   |======================          |
    2193.240     1335     991.3       59    SwPowerCap   |======================          |
    2243.339     1335     991.3       59    SwPowerCap   |======================          |
    2293.464     1335     991.2       59    SwPowerCap   |======================          |
    2344.553     1335     991.2       59    SwPowerCap   |======================          |
    2395.662     1335     991.3       59    SwPowerCap   |======================          |
    2446.640     1335     991.3       59    SwPowerCap   |======================          |
    2497.662     1335     991.1       59    SwPowerCap   |======================          |
    2548.816     1335     991.1       59    SwPowerCap   |======================          |
    2599.758     1335     990.7       59    SwPowerCap   |======================          |
    2650.753     1335     990.7       59    SwPowerCap   |======================          |
    2701.675     1335     992.2       60    SwPowerCap   |======================          |
    2752.663     1335     992.2       60    SwPowerCap   |======================          |
    2803.555     1335     992.4       60    SwPowerCap   |======================          |
    2854.674     1335     992.4       60    SwPowerCap   |======================          |
    2905.686     1335     992.3       60    SwPowerCap   |======================          |
    2956.821     1335     992.3       60    SwPowerCap   |======================          |
    3007.849     1335     992.9       60    SwPowerCap   |======================          |
    3058.886     1335     992.9       60    SwPowerCap   |======================          |
    3109.997     1335     992.8       60    SwPowerCap   |======================          |
    3161.013     1335     992.8       60    SwPowerCap   |======================          |
    3211.962     1335     992.9       60    SwPowerCap   |======================          |
    3262.875     1335     992.9       60    SwPowerCap   |======================          |
    3313.783     1320     992.3       60    SwPowerCap   |=====================           |
    3364.648     1320     992.3       60    SwPowerCap   |=====================           |
    3416.567     1335     992.6       60    SwPowerCap   |======================          |
    3467.539     1335     992.6       60    SwPowerCap   |======================          |
    3518.480     1335     993.0       60    SwPowerCap   |======================          |
    3568.573     1335     993.0       60    SwPowerCap   |======================          |
    3619.541     1335     993.3       60    SwPowerCap   |======================          |
    3670.607     1335     993.3       60    SwPowerCap   |======================          |
    3721.702     1335     993.4       60    SwPowerCap   |======================          |
    3772.798     1335     993.4       60    SwPowerCap   |======================          |
    3823.876     1305     992.8       60    SwPowerCap   |=====================           |
    3875.015     1305     992.8       60    SwPowerCap   |=====================           |
Average Runtime: 390.833 us
Average Throughput: 1406.62 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3829.706 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3831 J (avg 1000.5 W over window)
SM Clock: avg 1366.6 MHz sd 101.2 MHz min 1312 MHz max 1965 MHz
Power: avg 887.0 W min 219.753 W max 1008.23 W
Temp: avg 55.6 C min 40 C max 58 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.382     1965     219.8       40          none   |================================|
      65.459     1965     219.8       40          none   |================================|
     115.707     1395     305.2       49          none   |=======================         |
     166.639     1395     305.2       49          none   |=======================         |
     217.760     1387     385.4       51    SwPowerCap   |=======================         |
     268.613     1387     385.4       51    SwPowerCap   |=======================         |
     318.747     1395     464.9       52    SwPowerCap   |=======================         |
     369.616     1395     464.9       52    SwPowerCap   |=======================         |
     419.763     1395     548.5       54    SwPowerCap   |=======================         |
     470.616     1395     548.5       54    SwPowerCap   |=======================         |
     521.734     1395     634.3       54    SwPowerCap   |=======================         |
     572.604     1395     634.3       54    SwPowerCap   |=======================         |
     623.528     1380     716.9       55    SwPowerCap   |======================          |
     674.410     1380     716.9       55    SwPowerCap   |======================          |
     725.310     1312     788.7       55    SwPowerCap   |=====================           |
     776.271     1312     788.7       55    SwPowerCap   |=====================           |
     827.135     1350     849.4       55    SwPowerCap   |======================          |
     878.175     1350     849.4       55    SwPowerCap   |======================          |
     929.127     1327     934.0       55    SwPowerCap   |======================          |
     980.145     1327     934.0       55    SwPowerCap   |======================          |
    1031.227     1357    1008.2       56    SwPowerCap   |======================          |
    1082.230     1357    1008.2       56    SwPowerCap   |======================          |
    1133.308     1350    1007.7       56    SwPowerCap   |======================          |
    1184.275     1350    1007.7       56    SwPowerCap   |======================          |
    1235.391     1357    1007.3       56    SwPowerCap   |======================          |
    1286.329     1357    1007.3       56    SwPowerCap   |======================          |
    1337.428     1327    1004.1       56    SwPowerCap   |======================          |
    1388.385     1327    1004.1       56    SwPowerCap   |======================          |
    1438.530     1350    1000.4       56    SwPowerCap   |======================          |
    1489.454     1350    1000.4       56    SwPowerCap   |======================          |
    1540.397     1350     996.5       56    SwPowerCap   |======================          |
    1591.458     1350     996.5       56    SwPowerCap   |======================          |
    1642.376     1327     992.9       56    SwPowerCap   |======================          |
    1693.503     1327     992.9       56    SwPowerCap   |======================          |
    1744.443     1350     994.2       57    SwPowerCap   |======================          |
    1795.389     1350     994.2       57    SwPowerCap   |======================          |
    1846.316     1350     995.6       57    SwPowerCap   |======================          |
    1897.390     1342     995.6       57    SwPowerCap   |======================          |
    1948.414     1342     995.9       57    SwPowerCap   |======================          |
    1999.456     1327     995.7       57    SwPowerCap   |======================          |
    2049.716     1327     995.7       57    SwPowerCap   |======================          |
    2100.724     1350     995.2       57    SwPowerCap   |======================          |
    2151.819     1350     995.2       57    SwPowerCap   |======================          |
    2202.830     1350     994.6       57    SwPowerCap   |======================          |
    2253.909     1350     994.6       57    SwPowerCap   |======================          |
    2304.913     1350     994.3       57    SwPowerCap   |======================          |
    2355.019     1350     994.3       57    SwPowerCap   |======================          |
    2405.132     1342     994.2       57    SwPowerCap   |======================          |
    2456.260     1342     994.2       57    SwPowerCap   |======================          |
    2506.450     1327     994.5       57    SwPowerCap   |======================          |
    2557.582     1327     994.5       57    SwPowerCap   |======================          |
    2607.877     1350     994.8       57    SwPowerCap   |======================          |
    2658.110     1350     994.8       57    SwPowerCap   |======================          |
    2709.198     1327     994.6       57    SwPowerCap   |======================          |
    2759.334     1327     994.6       57    SwPowerCap   |======================          |
    2810.339     1350     994.8       57    SwPowerCap   |======================          |
    2861.434     1350     994.8       57    SwPowerCap   |======================          |
    2912.519     1350     994.7       57    SwPowerCap   |======================          |
    2963.577     1350     994.7       57    SwPowerCap   |======================          |
    3014.663     1342     995.1       57    SwPowerCap   |======================          |
    3065.659     1342     995.1       57    SwPowerCap   |======================          |
    3116.799     1342     995.4       57    SwPowerCap   |======================          |
    3167.931     1342     995.4       57    SwPowerCap   |======================          |
    3218.907     1342     995.4       58    SwPowerCap   |======================          |
    3270.015     1342     995.4       58    SwPowerCap   |======================          |
    3321.018     1327     995.5       58    SwPowerCap   |======================          |
    3371.155     1327     995.5       58    SwPowerCap   |======================          |
    3421.353     1350     995.3       58    SwPowerCap   |======================          |
    3472.289     1350     995.3       58    SwPowerCap   |======================          |
    3523.316     1342     995.4       58    SwPowerCap   |======================          |
    3574.265     1342     995.4       58    SwPowerCap   |======================          |
    3625.329     1342     995.5       58    SwPowerCap   |======================          |
    3676.197     1342     995.5       58    SwPowerCap   |======================          |
    3727.271     1350     996.3       58    SwPowerCap   |======================          |
    3778.355     1350     996.3       58    SwPowerCap   |======================          |
Average Runtime: 384.555 us
Average Throughput: 1429.59 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3936.981 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3890 J (avg 988.3 W over window)
SM Clock: avg 1341.2 MHz sd 76.5 MHz min 1290 MHz max 1965 MHz
Power: avg 895.0 W min 236.411 W max 1013.15 W
Temp: avg 51.4 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.339     1965     236.4       35          none   |================================|
      64.845     1462     291.0       44          none   |========================        |
     115.747     1462     291.0       44          none   |========================        |
     166.154     1350     374.0       45    SwPowerCap   |======================          |
     217.022     1350     374.0       45    SwPowerCap   |======================          |
     272.537     1387     460.4       47    SwPowerCap   |=======================         |
     323.303     1387     460.4       47    SwPowerCap   |=======================         |
     373.454     1372     539.6       49    SwPowerCap   |======================          |
     424.234     1372     539.6       49    SwPowerCap   |======================          |
     474.509     1380     619.5       49    SwPowerCap   |======================          |
     525.406     1380     619.5       49    SwPowerCap   |======================          |
     575.566     1290     687.4       49    SwPowerCap   |=====================           |
     626.420     1290     687.4       49    SwPowerCap   |=====================           |
     676.731     1312     759.2       50    SwPowerCap   |=====================           |
     727.615     1312     759.2       50    SwPowerCap   |=====================           |
     777.927     1320     831.8       50    SwPowerCap   |=====================           |
     828.859     1320     831.8       50    SwPowerCap   |=====================           |
     880.009     1335     906.2       51    SwPowerCap   |======================          |
     930.948     1335     906.2       51    SwPowerCap   |======================          |
     982.066     1327     979.9       51    SwPowerCap   |======================          |
    1032.488     1327     979.9       51    SwPowerCap   |======================          |
    1082.619     1327    1013.1       51    SwPowerCap   |======================          |
    1133.529     1327    1013.1       51    SwPowerCap   |======================          |
    1183.644     1327    1002.4       51    SwPowerCap   |======================          |
    1234.492     1327    1002.4       51    SwPowerCap   |======================          |
    1284.592     1327     999.4       52    SwPowerCap   |======================          |
    1335.407     1327     999.4       52    SwPowerCap   |======================          |
    1386.504     1327     995.5       52    SwPowerCap   |======================          |
    1437.410     1327     995.5       52    SwPowerCap   |======================          |
    1488.466     1327     989.3       52    SwPowerCap   |======================          |
    1539.507     1327     989.3       52    SwPowerCap   |======================          |
    1590.547     1327     992.2       52    SwPowerCap   |======================          |
    1641.539     1327     992.2       52    SwPowerCap   |======================          |
    1692.547     1327     994.4       52    SwPowerCap   |======================          |
    1743.686     1327     994.4       52    SwPowerCap   |======================          |
    1794.572     1327     995.5       52    SwPowerCap   |======================          |
    1845.626     1327     995.5       52    SwPowerCap   |======================          |
    1896.577     1327     995.5       52    SwPowerCap   |======================          |
    1947.724     1327     995.5       52    SwPowerCap   |======================          |
    1998.724     1327     995.2       52    SwPowerCap   |======================          |
    2049.329     1327     995.2       52    SwPowerCap   |======================          |
    2100.446     1327     994.9       53    SwPowerCap   |======================          |
    2151.416     1327     994.9       53    SwPowerCap   |======================          |
    2202.498     1327     995.2       53    SwPowerCap   |======================          |
    2253.430     1327     995.2       53    SwPowerCap   |======================          |
    2304.556     1327     995.3       53    SwPowerCap   |======================          |
    2355.481     1327     995.3       53    SwPowerCap   |======================          |
    2406.550     1327     995.2       53    SwPowerCap   |======================          |
    2457.599     1327     995.2       53    SwPowerCap   |======================          |
    2508.708     1327     995.4       53    SwPowerCap   |======================          |
    2559.772     1327     995.4       53    SwPowerCap   |======================          |
    2610.752     1327     995.3       53    SwPowerCap   |======================          |
    2661.817     1312     995.5       53    SwPowerCap   |=====================           |
    2712.823     1312     995.5       53    SwPowerCap   |=====================           |
    2763.873     1327     995.4       53    SwPowerCap   |======================          |
    2814.889     1327     995.4       53    SwPowerCap   |======================          |
    2865.930     1312     995.3       53    SwPowerCap   |=====================           |
    2917.006     1312     995.3       53    SwPowerCap   |=====================           |
    2967.955     1327     995.6       53    SwPowerCap   |======================          |
    3018.245     1327     995.6       53    SwPowerCap   |======================          |
    3069.293     1327     995.6       53    SwPowerCap   |======================          |
    3120.341     1327     995.6       53    SwPowerCap   |======================          |
    3171.445     1327     995.3       53    SwPowerCap   |======================          |
    3222.470     1327     995.3       53    SwPowerCap   |======================          |
    3273.508     1327     995.5       53    SwPowerCap   |======================          |
    3324.565     1327     995.5       53    SwPowerCap   |======================          |
    3375.647     1327     995.4       53    SwPowerCap   |======================          |
    3426.594     1327     995.4       53    SwPowerCap   |======================          |
    3477.687     1327     995.1       53    SwPowerCap   |======================          |
    3528.672     1327     995.1       53    SwPowerCap   |======================          |
    3579.695     1320     995.1       53    SwPowerCap   |=====================           |
    3630.719     1320     995.1       53    SwPowerCap   |=====================           |
    3681.663     1327     995.2       54    SwPowerCap   |======================          |
    3732.664     1327     995.2       54    SwPowerCap   |======================          |
    3783.629     1327     995.3       54    SwPowerCap   |======================          |
    3834.694     1327     995.3       54    SwPowerCap   |======================          |
    3885.737     1327     995.7       54    SwPowerCap   |======================          |
Average Runtime: 392.689 us
Average Throughput: 1399.98 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3919.935 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3869 J (avg 987.1 W over window)
SM Clock: avg 1343.3 MHz sd 126.4 MHz min 1305 MHz max 1965 MHz
Power: avg 890.1 W min 226.454 W max 1016.19 W
Temp: avg 60.5 C min 45 C max 63 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.342     1965     226.5       45          none   |================================|
      57.575     1965     226.5       45          none   |================================|
     108.341     1965     280.7       52          none   |================================|
     158.457     1357     280.7       52          none   |======================          |
     209.261     1357     367.0       55    SwPowerCap   |======================          |
     259.519     1357     367.0       55    SwPowerCap   |======================          |
     310.391     1357     451.9       57    SwPowerCap   |======================          |
     360.716     1357     526.5       58    SwPowerCap   |======================          |
     411.630     1357     526.5       58    SwPowerCap   |======================          |
     462.077     1357     616.3       59    SwPowerCap   |======================          |
     513.008     1357     616.3       59    SwPowerCap   |======================          |
     563.483     1357     697.5       60    SwPowerCap   |======================          |
     614.366     1357     697.5       60    SwPowerCap   |======================          |
     664.630     1312     766.2       59    SwPowerCap   |=====================           |
     715.502     1312     766.2       59    SwPowerCap   |=====================           |
     765.685     1305     838.4       60    SwPowerCap   |=====================           |
     816.568     1305     838.4       60    SwPowerCap   |=====================           |
     866.866     1305     911.5       60    SwPowerCap   |=====================           |
     917.734     1305     911.5       60    SwPowerCap   |=====================           |
     967.958     1305     983.5       60    SwPowerCap   |=====================           |
    1018.264     1305     983.5       60    SwPowerCap   |=====================           |
    1068.671     1327    1016.2       61    SwPowerCap   |======================          |
    1119.518     1327    1016.2       61    SwPowerCap   |======================          |
    1169.975     1305    1005.0       61    SwPowerCap   |=====================           |
    1220.817     1305    1005.0       61    SwPowerCap   |=====================           |
    1271.035     1305    1001.7       61    SwPowerCap   |=====================           |
    1321.924     1305    1001.7       61    SwPowerCap   |=====================           |
    1373.032     1320     996.9       61    SwPowerCap   |=====================           |
    1423.910     1320     996.9       61    SwPowerCap   |=====================           |
    1475.045     1305     992.3       61    SwPowerCap   |=====================           |
    1525.917     1305     992.3       61    SwPowerCap   |=====================           |
    1576.969     1327     987.4       61    SwPowerCap   |======================          |
    1627.847     1327     987.4       61    SwPowerCap   |======================          |
    1679.038     1305     992.1       62    SwPowerCap   |=====================           |
    1729.991     1305     992.1       62    SwPowerCap   |=====================           |
    1780.991     1305     993.3       61    SwPowerCap   |=====================           |
    1832.098     1305     993.3       61    SwPowerCap   |=====================           |
    1882.201     1335     994.0       62    SwPowerCap   |======================          |
    1933.279     1335     994.0       62    SwPowerCap   |======================          |
    1983.423     1305     994.7       62    SwPowerCap   |=====================           |
    2034.086     1305     994.7       62    SwPowerCap   |=====================           |
    2085.124     1320     994.5       62    SwPowerCap   |=====================           |
    2136.150     1320     994.5       62    SwPowerCap   |=====================           |
    2187.190     1305     993.8       62    SwPowerCap   |=====================           |
    2238.276     1305     993.8       62    SwPowerCap   |=====================           |
    2288.413     1305     992.8       62    SwPowerCap   |=====================           |
    2339.501     1305     992.8       62    SwPowerCap   |=====================           |
    2390.586     1320     992.7       62    SwPowerCap   |=====================           |
    2441.671     1320     992.7       62    SwPowerCap   |=====================           |
    2492.723     1305     993.0       62    SwPowerCap   |=====================           |
    2543.766     1305     993.0       62    SwPowerCap   |=====================           |
    2594.810     1305     992.8       62    SwPowerCap   |=====================           |
    2645.799     1305     992.8       62    SwPowerCap   |=====================           |
    2696.776     1305     991.4       62    SwPowerCap   |=====================           |
    2747.788     1305     991.4       62    SwPowerCap   |=====================           |
    2798.714     1305     991.5       62    SwPowerCap   |=====================           |
    2849.676     1305     991.5       62    SwPowerCap   |=====================           |
    2900.674     1305     991.4       62    SwPowerCap   |=====================           |
    2951.764     1305     991.4       62    SwPowerCap   |=====================           |
    3001.884     1327     991.2       62    SwPowerCap   |======================          |
    3052.771     1327     991.2       62    SwPowerCap   |======================          |
    3103.766     1305     991.6       62    SwPowerCap   |=====================           |
    3154.778     1305     991.6       62    SwPowerCap   |=====================           |
    3205.788     1320     991.0       62    SwPowerCap   |=====================           |
    3256.912     1320     991.0       62    SwPowerCap   |=====================           |
    3307.994     1305     991.5       62    SwPowerCap   |=====================           |
    3359.065     1305     991.5       62    SwPowerCap   |=====================           |
    3410.077     1305     991.4       63    SwPowerCap   |=====================           |
    3461.045     1320     991.4       63    SwPowerCap   |=====================           |
    3511.920     1320     990.6       63    SwPowerCap   |=====================           |
    3562.823     1320     990.6       63    SwPowerCap   |=====================           |
    3613.748     1320     990.6       63    SwPowerCap   |=====================           |
    3664.678     1320     991.0       63    SwPowerCap   |=====================           |
    3715.602     1320     991.0       63    SwPowerCap   |=====================           |
    3766.543     1320     990.9       63    SwPowerCap   |=====================           |
    3817.543     1320     990.9       63    SwPowerCap   |=====================           |
    3868.510     1305     991.7       63    SwPowerCap   |=====================           |
Average Runtime: 393.706 us
Average Throughput: 1396.36 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3984.881 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3861 J (avg 969.1 W over window)
SM Clock: avg 1291.4 MHz sd 117.1 MHz min 1237 MHz max 1965 MHz
Power: avg 887.7 W min 238.556 W max 1005.64 W
Temp: avg 50.7 C min 35 C max 53 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.690     1965     238.6       35          none   |================================|
      64.326     1965     238.6       35          none   |================================|
     114.536     1425     327.9       44    SwPowerCap   |=======================         |
     165.676     1425     327.9       44    SwPowerCap   |=======================         |
     215.810     1305     410.3       45    SwPowerCap   |=====================           |
     266.929     1305     410.3       45    SwPowerCap   |=====================           |
     317.966     1357     488.2       47    SwPowerCap   |======================          |
     369.018     1357     488.2       47    SwPowerCap   |======================          |
     420.047     1357     567.1       48    SwPowerCap   |======================          |
     471.045     1357     567.1       48    SwPowerCap   |======================          |
     522.073     1237     637.8       49    SwPowerCap   |====================            |
     573.052     1237     637.8       49    SwPowerCap   |====================            |
     624.102     1275     711.1       49    SwPowerCap   |=====================           |
     675.126     1275     711.1       49    SwPowerCap   |=====================           |
     726.225     1305     782.2       50    SwPowerCap   |=====================           |
     777.165     1305     782.2       50    SwPowerCap   |=====================           |
     828.271     1305     856.7       50    SwPowerCap   |=====================           |
     879.300     1305     856.7       50    SwPowerCap   |=====================           |
     930.237     1305     931.6       50    SwPowerCap   |=====================           |
     981.345     1305     931.6       50    SwPowerCap   |=====================           |
    1032.176     1305    1005.6       51    SwPowerCap   |=====================           |
    1083.310     1305    1005.6       51    SwPowerCap   |=====================           |
    1134.145     1237     998.6       51    SwPowerCap   |====================            |
    1184.253     1237     998.6       51    SwPowerCap   |====================            |
    1235.071     1237     995.2       51    SwPowerCap   |====================            |
    1286.237     1237     995.2       51    SwPowerCap   |====================            |
    1337.074     1290     988.7       51    SwPowerCap   |=====================           |
    1388.263     1290     988.7       51    SwPowerCap   |=====================           |
    1439.053     1305     984.9       51    SwPowerCap   |=====================           |
    1490.213     1305     984.9       51    SwPowerCap   |=====================           |
    1541.080     1237     986.7       51    SwPowerCap   |====================            |
    1592.166     1237     986.7       51    SwPowerCap   |====================            |
    1643.047     1290     988.0       51    SwPowerCap   |=====================           |
    1694.121     1290     988.0       51    SwPowerCap   |=====================           |
    1745.083     1237     990.1       52    SwPowerCap   |====================            |
    1796.125     1237     990.1       52    SwPowerCap   |====================            |
    1846.348     1275     988.6       51    SwPowerCap   |=====================           |
    1897.391     1275     988.6       51    SwPowerCap   |=====================           |
    1948.442     1237     988.2       52    SwPowerCap   |====================            |
    1999.371     1290     988.2       52    SwPowerCap   |=====================           |
    2050.327     1290     986.7       52    SwPowerCap   |=====================           |
    2101.318     1237     987.5       52    SwPowerCap   |====================            |
    2152.320     1237     987.5       52    SwPowerCap   |====================            |
    2203.339     1305     986.6       52    SwPowerCap   |=====================           |
    2254.293     1305     986.6       52    SwPowerCap   |=====================           |
    2305.302     1237     987.2       52    SwPowerCap   |====================            |
    2356.232     1237     987.2       52    SwPowerCap   |====================            |
    2407.421     1275     985.9       52    SwPowerCap   |=====================           |
    2458.348     1275     985.9       52    SwPowerCap   |=====================           |
    2509.462     1237     985.3       52    SwPowerCap   |====================            |
    2560.491     1237     985.3       52    SwPowerCap   |====================            |
    2611.544     1237     985.6       52    SwPowerCap   |====================            |
    2662.600     1237     985.6       52    SwPowerCap   |====================            |
    2713.604     1237     985.8       52    SwPowerCap   |====================            |
    2764.657     1237     985.8       52    SwPowerCap   |====================            |
    2815.587     1275     986.3       52    SwPowerCap   |=====================           |
    2866.659     1275     986.3       52    SwPowerCap   |=====================           |
    2917.650     1275     986.7       52    SwPowerCap   |=====================           |
    2968.607     1275     986.7       52    SwPowerCap   |=====================           |
    3019.240     1237     987.5       52    SwPowerCap   |====================            |
    3070.268     1237     987.5       52    SwPowerCap   |====================            |
    3121.387     1297     987.3       53    SwPowerCap   |=====================           |
    3172.563     1297     987.3       53    SwPowerCap   |=====================           |
    3222.701     1290     988.3       53    SwPowerCap   |=====================           |
    3272.924     1290     988.3       53    SwPowerCap   |=====================           |
    3323.096     1237     987.3       53    SwPowerCap   |====================            |
    3374.268     1237     987.3       53    SwPowerCap   |====================            |
    3425.336     1237     988.0       53    SwPowerCap   |====================            |
    3476.407     1237     988.0       53    SwPowerCap   |====================            |
    3527.419     1237     988.1       53    SwPowerCap   |====================            |
    3578.518     1237     988.1       53    SwPowerCap   |====================            |
    3628.799     1237     987.5       53    SwPowerCap   |====================            |
    3678.963     1237     987.5       53    SwPowerCap   |====================            |
    3729.093     1237     987.4       53    SwPowerCap   |====================            |
    3780.214     1237     987.4       53    SwPowerCap   |====================            |
    3831.372     1237     987.7       53    SwPowerCap   |====================            |
    3882.515     1237     987.7       53    SwPowerCap   |====================            |
    3933.541     1290     986.6       53    SwPowerCap   |=====================           |
Average Runtime: 399.657 us
Average Throughput: 1375.57 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3870.527 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3846 J (avg 993.9 W over window)
SM Clock: avg 1384.3 MHz sd 137.6 MHz min 1297 MHz max 1965 MHz
Power: avg 884.9 W min 206.409 W max 1023.66 W
Temp: avg 50.1 C min 34 C max 53 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.274     1965     206.4       34          none   |================================|
      57.773     1965     206.4       34          none   |================================|
     108.547     1965     256.1       41          none   |================================|
     159.602     1965     256.1       41          none   |================================|
     210.435     1335     353.8       44    SwPowerCap   |======================          |
     261.390     1365     353.8       44    SwPowerCap   |======================          |
     312.166     1365     430.9       46    SwPowerCap   |======================          |
     363.168     1387     520.6       47    SwPowerCap   |=======================         |
     413.867     1387     520.6       47    SwPowerCap   |=======================         |
     464.859     1402     605.2       48    SwPowerCap   |=======================         |
     515.624     1402     605.2       48    SwPowerCap   |=======================         |
     566.584     1297     681.4       48    SwPowerCap   |=====================           |
     617.362     1297     681.4       48    SwPowerCap   |=====================           |
     668.251     1342     747.3       49    SwPowerCap   |======================          |
     718.913     1342     747.3       49    SwPowerCap   |======================          |
     769.760     1350     836.6       49    SwPowerCap   |======================          |
     820.667     1350     836.6       49    SwPowerCap   |======================          |
     871.440     1350     909.6       50    SwPowerCap   |======================          |
     922.353     1350     909.6       50    SwPowerCap   |======================          |
     973.131     1365     984.7       50    SwPowerCap   |======================          |
    1023.687     1365     984.7       50    SwPowerCap   |======================          |
    1074.546     1350    1023.7       50    SwPowerCap   |======================          |
    1125.607     1350    1023.7       50    SwPowerCap   |======================          |
    1176.460     1350    1003.4       50    SwPowerCap   |======================          |
    1226.603     1350    1003.4       50    SwPowerCap   |======================          |
    1277.436     1350    1000.9       51    SwPowerCap   |======================          |
    1328.467     1350    1000.9       51    SwPowerCap   |======================          |
    1379.229     1350     994.7       51    SwPowerCap   |======================          |
    1430.259     1350     994.7       51    SwPowerCap   |======================          |
    1480.923     1350     989.5       51    SwPowerCap   |======================          |
    1531.896     1350     989.5       51    SwPowerCap   |======================          |
    1582.647     1350     987.8       51    SwPowerCap   |======================          |
    1633.513     1350     987.8       51    SwPowerCap   |======================          |
    1684.295     1342     991.6       51    SwPowerCap   |======================          |
    1735.269     1342     991.6       51    SwPowerCap   |======================          |
    1786.037     1350     992.0       51    SwPowerCap   |======================          |
    1836.995     1350     992.0       51    SwPowerCap   |======================          |
    1887.783     1350     992.6       51    SwPowerCap   |======================          |
    1938.813     1350     992.6       51    SwPowerCap   |======================          |
    1989.533     1350     991.3       51    SwPowerCap   |======================          |
    2039.633     1350     991.3       51    SwPowerCap   |======================          |
    2090.510     1365     989.2       52    SwPowerCap   |======================          |
    2141.655     1365     989.2       52    SwPowerCap   |======================          |
    2192.495     1350     990.6       52    SwPowerCap   |======================          |
    2243.586     1350     990.6       52    SwPowerCap   |======================          |
    2294.365     1350     990.9       52    SwPowerCap   |======================          |
    2345.513     1350     990.9       52    SwPowerCap   |======================          |
    2396.306     1350     991.7       52    SwPowerCap   |======================          |
    2447.399     1350     991.7       52    SwPowerCap   |======================          |
    2498.186     1350     991.7       52    SwPowerCap   |======================          |
    2549.211     1350     991.7       52    SwPowerCap   |======================          |
    2600.015     1350     992.3       52    SwPowerCap   |======================          |
    2650.988     1350     992.3       52    SwPowerCap   |======================          |
    2701.841     1350     990.5       52    SwPowerCap   |======================          |
    2752.928     1350     990.5       52    SwPowerCap   |======================          |
    2803.787     1350     990.6       52    SwPowerCap   |======================          |
    2854.814     1350     990.6       52    SwPowerCap   |======================          |
    2905.634     1365     990.5       52    SwPowerCap   |======================          |
    2956.688     1365     990.5       52    SwPowerCap   |======================          |
    3007.513     1350     992.2       52    SwPowerCap   |======================          |
    3058.594     1350     992.2       52    SwPowerCap   |======================          |
    3109.445     1350     992.1       52    SwPowerCap   |======================          |
    3159.536     1350     992.1       52    SwPowerCap   |======================          |
    3210.533     1350     990.8       52    SwPowerCap   |======================          |
    3260.726     1350     990.8       52    SwPowerCap   |======================          |
    3311.633     1350     990.9       52    SwPowerCap   |======================          |
    3361.720     1350     990.9       52    SwPowerCap   |======================          |
    3412.650     1350     990.5       52    SwPowerCap   |======================          |
    3462.709     1350     990.5       52    SwPowerCap   |======================          |
    3513.551     1350     990.6       53    SwPowerCap   |======================          |
    3564.584     1350     990.4       53    SwPowerCap   |======================          |
    3615.459     1350     990.4       53    SwPowerCap   |======================          |
    3666.530     1350     990.3       53    SwPowerCap   |======================          |
    3717.425     1350     990.3       53    SwPowerCap   |======================          |
    3768.453     1350     990.6       53    SwPowerCap   |======================          |
    3819.304     1350     990.6       53    SwPowerCap   |======================          |
Average Runtime: 386.352 us
Average Throughput: 1422.94 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3906.093 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3833 J (avg 981.3 W over window)
SM Clock: avg 1352.0 MHz sd 126.4 MHz min 1237 MHz max 1965 MHz
Power: avg 883.6 W min 228.526 W max 1013.34 W
Temp: avg 55.1 C min 39 C max 58 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.302     1965     228.5       39          none   |================================|
      54.491     1965     247.4       39          none   |================================|
     104.943     1965     247.4       39          none   |================================|
     155.795     1425     344.5       49          none   |=======================         |
     206.054     1425     344.5       49          none   |=======================         |
     256.832     1372     421.3       50    SwPowerCap   |======================          |
     306.947     1372     421.3       50    SwPowerCap   |======================          |
     357.715     1372     511.3       52    SwPowerCap   |======================          |
     407.961     1372     511.3       52    SwPowerCap   |======================          |
     458.734     1372     590.9       53    SwPowerCap   |======================          |
     508.846     1372     590.9       53    SwPowerCap   |======================          |
     559.685     1237     665.7       53    SwPowerCap   |====================            |
     610.840     1237     665.7       53    SwPowerCap   |====================            |
     661.664     1305     736.6       54    SwPowerCap   |=====================           |
     712.760     1305     736.6       54    SwPowerCap   |=====================           |
     763.608     1305     808.2       54    SwPowerCap   |=====================           |
     814.692     1305     808.2       54    SwPowerCap   |=====================           |
     865.674     1305     880.7       54    SwPowerCap   |=====================           |
     916.758     1305     880.7       54    SwPowerCap   |=====================           |
     967.674     1305     952.4       55    SwPowerCap   |=====================           |
    1018.140     1305     952.4       55    SwPowerCap   |=====================           |
    1069.210     1320    1013.3       55    SwPowerCap   |=====================           |
    1119.319     1320    1013.3       55    SwPowerCap   |=====================           |
    1170.468     1320     996.3       55    SwPowerCap   |=====================           |
    1221.561     1320     996.3       55    SwPowerCap   |=====================           |
    1272.655     1312     993.8       55    SwPowerCap   |=====================           |
    1323.675     1312     993.8       55    SwPowerCap   |=====================           |
    1374.744     1320     990.0       56    SwPowerCap   |=====================           |
    1425.661     1320     990.0       56    SwPowerCap   |=====================           |
    1475.790     1305     987.1       56    SwPowerCap   |=====================           |
    1526.650     1305     987.1       56    SwPowerCap   |=====================           |
    1576.838     1305     983.2       56    SwPowerCap   |=====================           |
    1627.778     1305     983.2       56    SwPowerCap   |=====================           |
    1678.085     1312     986.3       56    SwPowerCap   |=====================           |
    1728.946     1312     986.3       56    SwPowerCap   |=====================           |
    1779.086     1305     986.3       56    SwPowerCap   |=====================           |
    1829.927     1312     986.3       56    SwPowerCap   |=====================           |
    1880.162     1312     987.0       56    SwPowerCap   |=====================           |
    1930.902     1335     988.3       56    SwPowerCap   |======================          |
    1981.992     1335     988.3       56    SwPowerCap   |======================          |
    2032.925     1335     988.5       56    SwPowerCap   |======================          |
    2084.047     1335     988.5       56    SwPowerCap   |======================          |
    2134.898     1335     988.6       57    SwPowerCap   |======================          |
    2185.028     1335     988.6       57    SwPowerCap   |======================          |
    2235.812     1335     988.9       57    SwPowerCap   |======================          |
    2285.940     1335     988.9       57    SwPowerCap   |======================          |
    2336.806     1335     988.9       57    SwPowerCap   |======================          |
    2386.984     1335     988.9       57    SwPowerCap   |======================          |
    2437.855     1342     986.8       57    SwPowerCap   |======================          |
    2488.138     1342     986.8       57    SwPowerCap   |======================          |
    2539.059     1335     989.0       57    SwPowerCap   |======================          |
    2589.339     1335     989.0       57    SwPowerCap   |======================          |
    2640.274     1335     989.4       57    SwPowerCap   |======================          |
    2690.549     1335     989.4       57    SwPowerCap   |======================          |
    2741.412     1335     990.5       57    SwPowerCap   |======================          |
    2791.728     1335     990.5       57    SwPowerCap   |======================          |
    2842.605     1320     990.7       57    SwPowerCap   |=====================           |
    2893.140     1320     990.7       57    SwPowerCap   |=====================           |
    2944.033     1335     991.2       57    SwPowerCap   |======================          |
    2994.373     1335     991.2       57    SwPowerCap   |======================          |
    3044.538     1320     991.5       57    SwPowerCap   |=====================           |
    3095.703     1320     991.5       57    SwPowerCap   |=====================           |
    3146.461     1335     991.6       57    SwPowerCap   |======================          |
    3196.580     1335     991.6       57    SwPowerCap   |======================          |
    3247.341     1320     991.6       57    SwPowerCap   |=====================           |
    3297.594     1320     991.6       57    SwPowerCap   |=====================           |
    3348.443     1335     992.2       57    SwPowerCap   |======================          |
    3398.684     1335     992.2       57    SwPowerCap   |======================          |
    3449.524     1320     992.7       58    SwPowerCap   |=====================           |
    3499.831     1320     992.7       58    SwPowerCap   |=====================           |
    3550.735     1320     992.5       58    SwPowerCap   |=====================           |
    3601.082     1320     992.5       58    SwPowerCap   |=====================           |
    3651.957     1320     992.6       58    SwPowerCap   |=====================           |
    3702.273     1320     992.6       58    SwPowerCap   |=====================           |
    3753.202     1335     992.6       58    SwPowerCap   |======================          |
    3803.555     1335     992.6       58    SwPowerCap   |======================          |
    3854.605     1335     992.8       58    SwPowerCap   |======================          |
Average Runtime: 388.074 us
Average Throughput: 1416.62 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3919.661 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3868 J (avg 987.1 W over window)
SM Clock: avg 1364.0 MHz sd 122.2 MHz min 1312 MHz max 1965 MHz
Power: avg 886.9 W min 218.756 W max 1013.07 W
Temp: avg 53.0 C min 37 C max 56 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.318     1965     218.8       37          none   |================================|
      57.606     1965     246.8       46          none   |================================|
     107.736     1965     246.8       46          none   |================================|
     158.697     1372     339.3       46    SwPowerCap   |======================          |
     209.722     1372     339.3       46    SwPowerCap   |======================          |
     260.742     1395     420.6       47    SwPowerCap   |=======================         |
     311.722     1395     420.6       47    SwPowerCap   |=======================         |
     362.781     1387     505.9       50    SwPowerCap   |=======================         |
     413.635     1387     505.9       50    SwPowerCap   |=======================         |
     464.770     1387     589.2       51    SwPowerCap   |=======================         |
     516.546     1387     589.2       51    SwPowerCap   |=======================         |
     566.689     1312     664.7       51    SwPowerCap   |=====================           |
     617.494     1312     664.7       51    SwPowerCap   |=====================           |
     667.651     1327     739.8       51    SwPowerCap   |======================          |
     718.371     1327     739.8       51    SwPowerCap   |======================          |
     768.553     1335     812.6       52    SwPowerCap   |======================          |
     819.381     1335     812.6       52    SwPowerCap   |======================          |
     869.582     1335     887.3       52    SwPowerCap   |======================          |
     920.487     1335     887.3       52    SwPowerCap   |======================          |
     970.672     1335     961.3       53    SwPowerCap   |======================          |
    1021.305     1335     961.3       53    SwPowerCap   |======================          |
    1071.469     1335    1013.1       53    SwPowerCap   |======================          |
    1122.551     1335    1013.1       53    SwPowerCap   |======================          |
    1172.866     1335    1002.9       53    SwPowerCap   |======================          |
    1223.809     1335    1002.9       53    SwPowerCap   |======================          |
    1273.865     1335    1000.3       53    SwPowerCap   |======================          |
    1324.743     1335    1000.3       53    SwPowerCap   |======================          |
    1374.892     1335     996.7       53    SwPowerCap   |======================          |
    1425.649     1335     996.7       53    SwPowerCap   |======================          |
    1475.822     1335     992.6       54    SwPowerCap   |======================          |
    1526.650     1335     992.6       54    SwPowerCap   |======================          |
    1576.871     1335     993.2       54    SwPowerCap   |======================          |
    1627.694     1335     993.2       54    SwPowerCap   |======================          |
    1677.851     1335     993.9       54    SwPowerCap   |======================          |
    1728.695     1335     993.9       54    SwPowerCap   |======================          |
    1778.895     1335     994.3       54    SwPowerCap   |======================          |
    1829.808     1335     994.3       54    SwPowerCap   |======================          |
    1880.007     1335     994.3       54    SwPowerCap   |======================          |
    1930.955     1335     994.3       54    SwPowerCap   |======================          |
    1982.064     1342     994.8       54    SwPowerCap   |======================          |
    2033.059     1342     994.8       54    SwPowerCap   |======================          |
    2084.102     1335     994.8       54    SwPowerCap   |======================          |
    2135.249     1335     994.8       54    SwPowerCap   |======================          |
    2186.246     1335     994.1       54    SwPowerCap   |======================          |
    2237.300     1335     994.1       54    SwPowerCap   |======================          |
    2288.384     1335     994.0       54    SwPowerCap   |======================          |
    2339.415     1335     994.0       54    SwPowerCap   |======================          |
    2390.496     1335     993.7       55    SwPowerCap   |======================          |
    2441.495     1335     993.7       55    SwPowerCap   |======================          |
    2492.561     1335     993.9       55    SwPowerCap   |======================          |
    2543.648     1335     993.9       55    SwPowerCap   |======================          |
    2594.716     1335     993.9       55    SwPowerCap   |======================          |
    2645.864     1335     993.7       55    SwPowerCap   |======================          |
    2696.866     1335     993.7       55    SwPowerCap   |======================          |
    2747.986     1335     993.6       55    SwPowerCap   |======================          |
    2799.120     1335     993.6       55    SwPowerCap   |======================          |
    2850.178     1335     993.8       55    SwPowerCap   |======================          |
    2901.351     1335     993.8       55    SwPowerCap   |======================          |
    2952.422     1335     993.5       55    SwPowerCap   |======================          |
    3002.925     1335     993.5       55    SwPowerCap   |======================          |
    3053.074     1335     993.5       55    SwPowerCap   |======================          |
    3103.234     1335     993.5       55    SwPowerCap   |======================          |
    3154.335     1335     993.6       55    SwPowerCap   |======================          |
    3205.374     1335     993.6       55    SwPowerCap   |======================          |
    3256.504     1335     993.8       55    SwPowerCap   |======================          |
    3307.604     1335     993.8       55    SwPowerCap   |======================          |
    3358.653     1335     993.8       55    SwPowerCap   |======================          |
    3409.800     1335     993.8       55    SwPowerCap   |======================          |
    3460.935     1335     994.3       55    SwPowerCap   |======================          |
    3512.092     1335     994.3       55    SwPowerCap   |======================          |
    3562.209     1312     994.5       55    SwPowerCap   |=====================           |
    3613.318     1312     994.5       55    SwPowerCap   |=====================           |
    3664.458     1342     995.2       55    SwPowerCap   |======================          |
    3715.500     1342     995.2       55    SwPowerCap   |======================          |
    3766.567     1342     995.4       56    SwPowerCap   |======================          |
    3817.533     1342     995.4       56    SwPowerCap   |======================          |
    3868.488     1342     995.8       56    SwPowerCap   |======================          |
Average Runtime: 388.854 us
Average Throughput: 1413.78 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3969.384 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3942 J (avg 993.2 W over window)
SM Clock: avg 1356.4 MHz sd 113.7 MHz min 1297 MHz max 1965 MHz
Power: avg 892.0 W min 230.493 W max 1011.48 W
Temp: avg 54.8 C min 39 C max 57 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.633     1965     230.5       39          none   |================================|
      63.813     1890     285.6       48          none   |=============================== |
     114.711     1890     285.6       48          none   |=============================== |
     164.872     1402     374.9       50    SwPowerCap   |=======================         |
     215.763     1402     374.9       50    SwPowerCap   |=======================         |
     266.165     1357     455.5       50    SwPowerCap   |======================          |
     317.052     1357     455.5       50    SwPowerCap   |======================          |
     367.420     1387     540.4       52    SwPowerCap   |=======================         |
     418.252     1387     540.4       52    SwPowerCap   |=======================         |
     468.506     1357     615.2       53    SwPowerCap   |======================          |
     519.339     1357     615.2       53    SwPowerCap   |======================          |
     569.437     1372     692.3       53    SwPowerCap   |======================          |
     620.254     1372     692.3       53    SwPowerCap   |======================          |
     671.326     1297     762.5       53    SwPowerCap   |=====================           |
     722.084     1297     762.5       53    SwPowerCap   |=====================           |
     773.207     1320     834.2       54    SwPowerCap   |=====================           |
     824.002     1320     834.2       54    SwPowerCap   |=====================           |
     875.166     1327     909.1       54    SwPowerCap   |======================          |
     925.924     1327     909.1       54    SwPowerCap   |======================          |
     976.166     1320     981.4       54    SwPowerCap   |=====================           |
    1026.698     1320     981.4       54    SwPowerCap   |=====================           |
    1077.166     1342    1011.5       55    SwPowerCap   |======================          |
    1128.011     1342    1011.5       55    SwPowerCap   |======================          |
    1178.411     1335     997.9       55    SwPowerCap   |======================          |
    1229.355     1335     997.9       55    SwPowerCap   |======================          |
    1279.628     1335     995.5       55    SwPowerCap   |======================          |
    1330.500     1335     995.5       55    SwPowerCap   |======================          |
    1380.654     1342     990.1       55    SwPowerCap   |======================          |
    1431.547     1342     990.1       55    SwPowerCap   |======================          |
    1482.691     1320     986.6       55    SwPowerCap   |=====================           |
    1533.597     1320     986.6       55    SwPowerCap   |=====================           |
    1583.866     1350     981.9       55    SwPowerCap   |======================          |
    1634.749     1350     981.9       55    SwPowerCap   |======================          |
    1685.155     1335     985.4       55    SwPowerCap   |======================          |
    1735.988     1335     985.4       55    SwPowerCap   |======================          |
    1786.169     1350     988.2       56    SwPowerCap   |======================          |
    1836.992     1350     988.2       56    SwPowerCap   |======================          |
    1888.110     1320     988.2       56    SwPowerCap   |=====================           |
    1938.877     1320     988.2       56    SwPowerCap   |=====================           |
    1989.851     1320     988.4       56    SwPowerCap   |=====================           |
    2040.399     1320     988.4       56    SwPowerCap   |=====================           |
    2092.334     1312     988.2       56    SwPowerCap   |=====================           |
    2143.264     1312     988.2       56    SwPowerCap   |=====================           |
    2194.251     1335     988.2       56    SwPowerCap   |======================          |
    2245.260     1335     988.2       56    SwPowerCap   |======================          |
    2296.254     1335     989.5       56    SwPowerCap   |======================          |
    2347.310     1335     989.5       56    SwPowerCap   |======================          |
    2398.331     1335     989.0       56    SwPowerCap   |======================          |
    2449.398     1335     989.0       56    SwPowerCap   |======================          |
    2500.417     1327     988.9       56    SwPowerCap   |======================          |
    2551.435     1327     988.9       56    SwPowerCap   |======================          |
    2602.467     1312     990.1       56    SwPowerCap   |=====================           |
    2653.395     1312     990.1       56    SwPowerCap   |=====================           |
    2704.226     1335     990.0       56    SwPowerCap   |======================          |
    2755.197     1335     990.0       56    SwPowerCap   |======================          |
    2806.095     1327     989.6       56    SwPowerCap   |======================          |
    2857.009     1327     989.6       56    SwPowerCap   |======================          |
    2907.749     1312     989.0       57    SwPowerCap   |=====================           |
    2958.787     1312     989.0       57    SwPowerCap   |=====================           |
    3009.694     1327     989.3       56    SwPowerCap   |======================          |
    3059.821     1327     989.3       56    SwPowerCap   |======================          |
    3110.602     1312     989.9       57    SwPowerCap   |=====================           |
    3160.733     1327     989.9       57    SwPowerCap   |======================          |
    3211.478     1327     989.7       57    SwPowerCap   |======================          |
    3261.629     1335     989.7       57    SwPowerCap   |======================          |
    3312.446     1335     988.8       57    SwPowerCap   |======================          |
    3362.615     1335     990.0       57    SwPowerCap   |======================          |
    3413.507     1335     990.0       57    SwPowerCap   |======================          |
    3463.838     1327     990.1       57    SwPowerCap   |======================          |
    3514.742     1327     990.1       57    SwPowerCap   |======================          |
    3564.946     1327     989.5       57    SwPowerCap   |======================          |
    3615.831     1327     989.5       57    SwPowerCap   |======================          |
    3665.943     1335     990.9       57    SwPowerCap   |======================          |
    3716.838     1335     990.9       57    SwPowerCap   |======================          |
    3766.942     1312     989.9       57    SwPowerCap   |=====================           |
    3817.838     1312     989.9       57    SwPowerCap   |=====================           |
    3868.011     1327     989.9       57    SwPowerCap   |======================          |
    3918.845     1327     989.9       57    SwPowerCap   |======================          |
Average Runtime: 395.251 us
Average Throughput: 1390.9 TFLOP/s
```

</details>

### 8192x4096x16384

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4170.836 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4082 J (avg 978.9 W over window)
SM Clock: avg 1188.9 MHz sd 143.0 MHz min 1065 MHz max 1965 MHz
Power: avg 893.7 W min 263.455 W max 1001.21 W
Temp: avg 66.9 C min 52 C max 70 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.442     1965     263.5       52          none   |================================|
      58.158     1965     263.5       52          none   |================================|
     108.812     1492     318.6       59          none   |========================        |
     159.893     1492     318.6       59          none   |========================        |
     210.584     1305     397.9       62    SwPowerCap   |=====================           |
     261.586     1305     397.9       62    SwPowerCap   |=====================           |
     312.035     1252     472.1       63    SwPowerCap   |====================            |
     363.068     1252     472.1       63    SwPowerCap   |====================            |
     413.312     1237     550.6       64    SwPowerCap   |====================            |
     464.168     1237     550.6       64    SwPowerCap   |====================            |
     514.311     1260     626.9       65    SwPowerCap   |=====================           |
     565.305     1260     626.9       65    SwPowerCap   |=====================           |
     615.837     1065     709.4       65    SwPowerCap   |=================               |
     666.778     1065     709.4       65    SwPowerCap   |=================               |
     717.151     1110     766.5       65    SwPowerCap   |==================              |
     768.063     1110     766.5       65    SwPowerCap   |==================              |
     818.579     1132     853.5       66    SwPowerCap   |==================              |
     869.570     1132     853.5       66    SwPowerCap   |==================              |
     919.921     1087     911.3       66    SwPowerCap   |==================              |
     970.913     1087     911.3       66    SwPowerCap   |==================              |
    1021.521     1147     997.4       66    SwPowerCap   |===================             |
    1072.588     1147     997.4       66    SwPowerCap   |===================             |
    1123.255     1147    1001.2       67    SwPowerCap   |===================             |
    1174.308     1147    1001.2       67    SwPowerCap   |===================             |
    1224.948     1237     995.0       67    SwPowerCap   |====================            |
    1275.974     1237     995.0       67    SwPowerCap   |====================            |
    1326.449     1125     994.2       68    SwPowerCap   |==================              |
    1377.309     1125     994.2       68    SwPowerCap   |==================              |
    1427.569     1147     987.0       67    SwPowerCap   |===================             |
    1478.431     1147     987.0       67    SwPowerCap   |===================             |
    1528.591     1140     984.4       67    SwPowerCap   |===================             |
    1579.450     1140     984.4       67    SwPowerCap   |===================             |
    1630.047     1147     986.6       68    SwPowerCap   |===================             |
    1680.932     1147     986.6       68    SwPowerCap   |===================             |
    1731.529     1147     990.3       68    SwPowerCap   |===================             |
    1782.585     1147     990.3       68    SwPowerCap   |===================             |
    1833.168     1132     990.6       68    SwPowerCap   |==================              |
    1884.172     1147     990.6       68    SwPowerCap   |===================             |
    1934.584     1147     989.7       68    SwPowerCap   |===================             |
    1985.632     1192     988.1       68    SwPowerCap   |===================             |
    2036.255     1192     988.1       68    SwPowerCap   |===================             |
    2087.168     1140     988.4       68    SwPowerCap   |===================             |
    2137.702     1140     988.4       68    SwPowerCap   |===================             |
    2188.655     1147     990.3       68    SwPowerCap   |===================             |
    2238.981     1147     990.3       68    SwPowerCap   |===================             |
    2289.971     1192     988.3       68    SwPowerCap   |===================             |
    2340.283     1192     988.3       68    SwPowerCap   |===================             |
    2391.156     1192     992.8       68    SwPowerCap   |===================             |
    2441.287     1192     992.8       68    SwPowerCap   |===================             |
    2492.189     1125     991.9       68    SwPowerCap   |==================              |
    2543.300     1125     991.9       68    SwPowerCap   |==================              |
    2594.257     1125     991.5       68    SwPowerCap   |==================              |
    2644.407     1125     991.5       68    SwPowerCap   |==================              |
    2695.385     1132     990.0       68    SwPowerCap   |==================              |
    2746.380     1132     990.0       68    SwPowerCap   |==================              |
    2797.490     1125     991.1       68    SwPowerCap   |==================              |
    2848.695     1125     991.1       68    SwPowerCap   |==================              |
    2899.874     1102     990.9       69    SwPowerCap   |==================              |
    2950.999     1102     990.9       69    SwPowerCap   |==================              |
    3002.156     1185     994.3       69    SwPowerCap   |===================             |
    3053.277     1185     994.3       69    SwPowerCap   |===================             |
    3104.433     1132     994.7       69    SwPowerCap   |==================              |
    3155.373     1132     994.7       69    SwPowerCap   |==================              |
    3206.398     1147     994.4       69    SwPowerCap   |===================             |
    3257.239     1147     994.4       69    SwPowerCap   |===================             |
    3307.396     1170     993.5       69    SwPowerCap   |===================             |
    3358.246     1170     993.5       69    SwPowerCap   |===================             |
    3409.392     1275     995.5       69    SwPowerCap   |=====================           |
    3460.215     1275     995.5       69    SwPowerCap   |=====================           |
    3510.392     1117     995.1       69    SwPowerCap   |==================              |
    3561.288     1117     995.1       69    SwPowerCap   |==================              |
    3611.745     1147     995.8       69    SwPowerCap   |===================             |
    3662.851     1147     995.8       69    SwPowerCap   |===================             |
    3713.471     1140     996.5       69    SwPowerCap   |===================             |
    3764.500     1140     996.5       69    SwPowerCap   |===================             |
    3814.965     1140     995.9       69    SwPowerCap   |===================             |
    3865.949     1140     995.9       69    SwPowerCap   |===================             |
    3916.362     1132     997.2       69    SwPowerCap   |==================              |
    3967.403     1132     997.2       69    SwPowerCap   |==================              |
    4017.963     1177     995.9       69    SwPowerCap   |===================             |
    4068.932     1177     995.9       69    SwPowerCap   |===================             |
    4119.474     1312     998.4       70    SwPowerCap   |=====================           |
Average Runtime: 833.354 us
Average Throughput: 1319.38 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4219.886 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4129 J (avg 978.7 W over window)
SM Clock: avg 1167.3 MHz sd 160.8 MHz min 1057 MHz max 1965 MHz
Power: avg 895.2 W min 216.018 W max 1014.34 W
Temp: avg 46.3 C min 30 C max 49 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.343     1965     216.0       30          none   |================================|
      55.920     1965     216.0       30          none   |================================|
     106.782     1747     310.9       39          none   |============================    |
     157.192     1747     310.9       39          none   |============================    |
     208.053     1095     395.5       41    SwPowerCap   |==================              |
     258.196     1095     395.5       41    SwPowerCap   |==================              |
     309.035     1245     482.4       43    SwPowerCap   |====================            |
     360.163     1245     482.4       43    SwPowerCap   |====================            |
     411.062     1125     561.6       43    SwPowerCap   |==================              |
     462.106     1125     561.6       43    SwPowerCap   |==================              |
     513.071     1132     637.4       44    SwPowerCap   |==================              |
     563.171     1132     637.4       44    SwPowerCap   |==================              |
     614.196     1110     710.3       44    SwPowerCap   |==================              |
     665.363     1110     710.3       44    SwPowerCap   |==================              |
     716.375     1110     783.5       45    SwPowerCap   |==================              |
     767.438     1110     783.5       45    SwPowerCap   |==================              |
     818.520     1140     859.7       45    SwPowerCap   |===================             |
     869.625     1140     859.7       45    SwPowerCap   |===================             |
     920.637     1140     936.6       46    SwPowerCap   |===================             |
     971.736     1140     936.6       46    SwPowerCap   |===================             |
    1022.442     1110    1014.3       46    SwPowerCap   |==================              |
    1073.541     1110    1014.3       46    SwPowerCap   |==================              |
    1124.658     1185     999.7       46    SwPowerCap   |===================             |
    1175.737     1185     999.7       46    SwPowerCap   |===================             |
    1225.881     1117     997.0       46    SwPowerCap   |==================              |
    1277.043     1117     997.0       46    SwPowerCap   |==================              |
    1328.211     1125     994.2       47    SwPowerCap   |==================              |
    1378.390     1125     994.2       47    SwPowerCap   |==================              |
    1429.462     1177     991.9       47    SwPowerCap   |===================             |
    1480.471     1177     991.9       47    SwPowerCap   |===================             |
    1531.542     1162     990.3       47    SwPowerCap   |===================             |
    1582.559     1162     990.3       47    SwPowerCap   |===================             |
    1633.619     1162     993.5       47    SwPowerCap   |===================             |
    1684.683     1162     993.5       47    SwPowerCap   |===================             |
    1735.748     1132     994.2       47    SwPowerCap   |==================              |
    1786.835     1132     994.2       47    SwPowerCap   |==================              |
    1836.971     1192     994.4       47    SwPowerCap   |===================             |
    1887.950     1192     994.4       47    SwPowerCap   |===================             |
    1939.063     1207     993.1       47    SwPowerCap   |====================            |
    1989.904     1207     993.1       47    SwPowerCap   |====================            |
    2040.648     1140     989.3       47    SwPowerCap   |===================             |
    2091.429     1140     989.3       47    SwPowerCap   |===================             |
    2142.543     1132     991.0       47    SwPowerCap   |==================              |
    2193.282     1132     991.0       47    SwPowerCap   |==================              |
    2244.460     1140     991.7       47    SwPowerCap   |===================             |
    2295.253     1140     991.7       47    SwPowerCap   |===================             |
    2345.433     1132     990.8       48    SwPowerCap   |==================              |
    2396.253     1132     990.8       48    SwPowerCap   |==================              |
    2446.436     1117     987.9       48    SwPowerCap   |==================              |
    2497.236     1117     987.9       48    SwPowerCap   |==================              |
    2547.418     1140     988.6       48    SwPowerCap   |===================             |
    2598.280     1140     988.6       48    SwPowerCap   |===================             |
    2648.634     1102     987.8       48    SwPowerCap   |==================              |
    2699.488     1102     987.8       48    SwPowerCap   |==================              |
    2749.800     1140     988.2       48    SwPowerCap   |===================             |
    2800.659     1140     988.2       48    SwPowerCap   |===================             |
    2850.809     1140     988.8       48    SwPowerCap   |===================             |
    2901.786     1065     988.8       48    SwPowerCap   |=================               |
    2951.931     1065     993.0       48    SwPowerCap   |=================               |
    3002.794     1117     993.0       48    SwPowerCap   |==================              |
    3053.084     1117     992.4       48    SwPowerCap   |==================              |
    3103.958     1110     990.2       48    SwPowerCap   |==================              |
    3154.286     1110     990.2       48    SwPowerCap   |==================              |
    3205.175     1095     990.7       48    SwPowerCap   |==================              |
    3255.490     1095     990.7       48    SwPowerCap   |==================              |
    3306.245     1117     990.1       48    SwPowerCap   |==================              |
    3356.580     1117     990.1       48    SwPowerCap   |==================              |
    3407.342     1057     991.5       48    SwPowerCap   |=================               |
    3457.628     1057     991.5       48    SwPowerCap   |=================               |
    3508.443     1140     991.5       48    SwPowerCap   |===================             |
    3559.592     1140     991.5       48    SwPowerCap   |===================             |
    3610.364     1080     992.8       48    SwPowerCap   |==================              |
    3661.488     1080     992.8       48    SwPowerCap   |==================              |
    3712.233     1117     993.1       49    SwPowerCap   |==================              |
    3763.294     1117     993.1       49    SwPowerCap   |==================              |
    3814.108     1117     991.1       49    SwPowerCap   |==================              |
    3864.364     1117     991.1       49    SwPowerCap   |==================              |
    3915.169     1140     989.5       49    SwPowerCap   |===================             |
    3965.508     1140     989.5       49    SwPowerCap   |===================             |
    4016.688     1110     989.7       49    SwPowerCap   |==================              |
    4067.109     1110     989.7       49    SwPowerCap   |==================              |
    4117.997     1185     989.2       49    SwPowerCap   |===================             |
    4168.473     1185     989.2       49    SwPowerCap   |===================             |
Average Runtime: 846.205 us
Average Throughput: 1299.34 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4123.689 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4107 J (avg 996.2 W over window)
SM Clock: avg 1179.2 MHz sd 130.1 MHz min 1102 MHz max 1965 MHz
Power: avg 890.3 W min 226.035 W max 1007.38 W
Temp: avg 56.5 C min 41 C max 59 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.450     1965     226.0       41          none   |================================|
      57.236     1965     226.0       41          none   |================================|
     107.642     1342     318.5       52          none   |======================          |
     158.603     1342     318.5       52          none   |======================          |
     208.925     1162     400.4       52    SwPowerCap   |===================             |
     259.965     1162     400.4       52    SwPowerCap   |===================             |
     310.447     1170     485.1       54    SwPowerCap   |===================             |
     361.604     1170     485.1       54    SwPowerCap   |===================             |
     412.086     1147     565.8       54    SwPowerCap   |===================             |
     463.081     1147     565.8       54    SwPowerCap   |===================             |
     513.645     1237     648.0       55    SwPowerCap   |====================            |
     564.643     1237     648.0       55    SwPowerCap   |====================            |
     615.232     1117     717.0       55    SwPowerCap   |==================              |
     666.162     1117     717.0       55    SwPowerCap   |==================              |
     716.547     1132     788.8       55    SwPowerCap   |==================              |
     767.438     1132     788.8       55    SwPowerCap   |==================              |
     817.779     1140     861.7       56    SwPowerCap   |===================             |
     868.644     1140     861.7       56    SwPowerCap   |===================             |
     918.916     1155     934.6       57    SwPowerCap   |===================             |
     969.782     1155     934.6       57    SwPowerCap   |===================             |
    1020.267     1155    1007.4       57    SwPowerCap   |===================             |
    1071.074     1155    1007.4       57    SwPowerCap   |===================             |
    1121.535     1162    1005.4       57    SwPowerCap   |===================             |
    1172.372     1162    1005.4       57    SwPowerCap   |===================             |
    1222.795     1155     997.2       57    SwPowerCap   |===================             |
    1273.723     1155     997.2       57    SwPowerCap   |===================             |
    1324.193     1140     993.0       57    SwPowerCap   |===================             |
    1375.202     1140     993.0       57    SwPowerCap   |===================             |
    1425.699     1155     987.4       57    SwPowerCap   |===================             |
    1476.709     1155     987.4       57    SwPowerCap   |===================             |
    1527.169     1162     981.6       57    SwPowerCap   |===================             |
    1578.116     1162     981.6       57    SwPowerCap   |===================             |
    1628.752     1132     984.7       57    SwPowerCap   |==================              |
    1679.788     1132     984.7       57    SwPowerCap   |==================              |
    1730.147     1170     986.2       57    SwPowerCap   |===================             |
    1780.997     1170     986.2       57    SwPowerCap   |===================             |
    1831.251     1155     986.0       57    SwPowerCap   |===================             |
    1882.127     1155     986.0       57    SwPowerCap   |===================             |
    1932.403     1170     986.2       57    SwPowerCap   |===================             |
    1983.232     1170     986.2       57    SwPowerCap   |===================             |
    2033.564     1140     985.7       57    SwPowerCap   |===================             |
    2084.374     1140     985.7       57    SwPowerCap   |===================             |
    2134.710     1102     986.6       57    SwPowerCap   |==================              |
    2185.590     1102     986.6       57    SwPowerCap   |==================              |
    2236.181     1177     983.2       57    SwPowerCap   |===================             |
    2287.188     1177     983.2       57    SwPowerCap   |===================             |
    2337.776     1155     981.3       57    SwPowerCap   |===================             |
    2388.712     1155     981.3       57    SwPowerCap   |===================             |
    2439.120     1162     983.1       57    SwPowerCap   |===================             |
    2490.050     1162     983.1       57    SwPowerCap   |===================             |
    2540.485     1155     983.3       58    SwPowerCap   |===================             |
    2591.444     1155     983.3       58    SwPowerCap   |===================             |
    2642.000     1147     983.9       58    SwPowerCap   |===================             |
    2692.903     1147     983.9       58    SwPowerCap   |===================             |
    2743.351     1147     984.4       58    SwPowerCap   |===================             |
    2794.270     1147     984.4       58    SwPowerCap   |===================             |
    2845.426     1185     985.1       58    SwPowerCap   |===================             |
    2896.367     1185     985.1       58    SwPowerCap   |===================             |
    2947.440     1200     985.9       58    SwPowerCap   |====================            |
    2998.357     1147     985.9       58    SwPowerCap   |===================             |
    3049.400     1147     987.1       58    SwPowerCap   |===================             |
    3100.402     1162     984.0       58    SwPowerCap   |===================             |
    3150.563     1162     984.0       58    SwPowerCap   |===================             |
    3201.648     1140     985.0       58    SwPowerCap   |===================             |
    3252.819     1140     985.0       58    SwPowerCap   |===================             |
    3303.943     1155     987.0       58    SwPowerCap   |===================             |
    3355.024     1155     987.0       58    SwPowerCap   |===================             |
    3406.154     1170     986.4       58    SwPowerCap   |===================             |
    3458.060     1170     986.4       58    SwPowerCap   |===================             |
    3508.306     1177     986.8       59    SwPowerCap   |===================             |
    3559.143     1177     986.8       59    SwPowerCap   |===================             |
    3609.358     1125     986.3       58    SwPowerCap   |==================              |
    3660.181     1125     986.3       58    SwPowerCap   |==================              |
    3710.359     1140     986.0       59    SwPowerCap   |===================             |
    3761.201     1140     986.0       59    SwPowerCap   |===================             |
    3811.332     1140     985.7       59    SwPowerCap   |===================             |
    3862.170     1140     985.7       59    SwPowerCap   |===================             |
    3912.355     1147     986.1       59    SwPowerCap   |===================             |
    3963.339     1147     986.1       59    SwPowerCap   |===================             |
    4021.886     1162     984.7       59    SwPowerCap   |===================             |
    4072.868     1162     984.7       59    SwPowerCap   |===================             |
Average Runtime: 822.018 us
Average Throughput: 1337.58 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4176.186 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4062 J (avg 972.9 W over window)
SM Clock: avg 1180.4 MHz sd 136.3 MHz min 1080 MHz max 1965 MHz
Power: avg 891.8 W min 222.427 W max 1006.6 W
Temp: avg 49.9 C min 34 C max 53 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.336     1965     222.4       34          none   |================================|
      62.030     1965     222.4       34          none   |================================|
     112.275     1417     308.3       42          none   |=======================         |
     163.218     1417     308.3       42          none   |=======================         |
     213.575     1102     396.3       44    SwPowerCap   |==================              |
     264.431     1102     396.3       44    SwPowerCap   |==================              |
     314.714     1237     480.9       45    SwPowerCap   |====================            |
     365.507     1237     480.9       45    SwPowerCap   |====================            |
     415.781     1207     565.6       47    SwPowerCap   |====================            |
     466.575     1207     565.6       47    SwPowerCap   |====================            |
     516.887     1252     641.0       48    SwPowerCap   |====================            |
     567.641     1252     641.0       48    SwPowerCap   |====================            |
     618.688     1095     696.7       47    SwPowerCap   |==================              |
     669.509     1095     696.7       47    SwPowerCap   |==================              |
     720.635     1177     786.3       48    SwPowerCap   |===================             |
     771.438     1177     786.3       48    SwPowerCap   |===================             |
     822.552     1080     857.9       48    SwPowerCap   |==================              |
     873.304     1080     857.9       48    SwPowerCap   |==================              |
     923.453     1140     932.2       49    SwPowerCap   |===================             |
     974.332     1140     932.2       49    SwPowerCap   |===================             |
    1025.305     1125    1006.6       49    SwPowerCap   |==================              |
    1076.187     1125    1006.6       49    SwPowerCap   |==================              |
    1126.569     1140    1001.7       49    SwPowerCap   |===================             |
    1177.479     1140    1001.7       49    SwPowerCap   |===================             |
    1227.769     1132     998.5       50    SwPowerCap   |==================              |
    1278.697     1132     998.5       50    SwPowerCap   |==================              |
    1329.826     1155     992.0       50    SwPowerCap   |===================             |
    1380.744     1155     992.0       50    SwPowerCap   |===================             |
    1430.848     1207     989.3       50    SwPowerCap   |====================            |
    1481.683     1207     989.3       50    SwPowerCap   |====================            |
    1531.981     1132     986.1       50    SwPowerCap   |==================              |
    1582.822     1132     986.1       50    SwPowerCap   |==================              |
    1633.129     1200     989.5       50    SwPowerCap   |====================            |
    1683.945     1200     989.5       50    SwPowerCap   |====================            |
    1734.325     1110     987.9       51    SwPowerCap   |==================              |
    1785.080     1110     987.9       51    SwPowerCap   |==================              |
    1835.305     1155     991.6       51    SwPowerCap   |===================             |
    1886.038     1155     991.6       51    SwPowerCap   |===================             |
    1937.095     1102     989.9       51    SwPowerCap   |==================              |
    1987.913     1102     989.9       51    SwPowerCap   |==================              |
    2038.970     1140     989.2       51    SwPowerCap   |===================             |
    2089.787     1162     989.2       51    SwPowerCap   |===================             |
    2140.878     1162     988.7       51    SwPowerCap   |===================             |
    2191.690     1102     986.0       51    SwPowerCap   |==================              |
    2242.849     1102     986.0       51    SwPowerCap   |==================              |
    2293.566     1207     987.5       51    SwPowerCap   |====================            |
    2343.829     1207     987.5       51    SwPowerCap   |====================            |
    2394.574     1200     988.5       51    SwPowerCap   |====================            |
    2444.870     1200     988.5       51    SwPowerCap   |====================            |
    2495.755     1140     986.0       52    SwPowerCap   |===================             |
    2546.261     1140     986.0       52    SwPowerCap   |===================             |
    2597.146     1177     987.9       52    SwPowerCap   |===================             |
    2647.518     1177     987.9       52    SwPowerCap   |===================             |
    2698.403     1177     988.5       52    SwPowerCap   |===================             |
    2749.564     1177     988.5       52    SwPowerCap   |===================             |
    2800.435     1110     990.0       52    SwPowerCap   |==================              |
    2851.563     1110     990.0       52    SwPowerCap   |==================              |
    2902.430     1140     989.7       52    SwPowerCap   |===================             |
    2953.564     1140     989.7       52    SwPowerCap   |===================             |
    3003.790     1147     990.2       52    SwPowerCap   |===================             |
    3053.857     1147     990.2       52    SwPowerCap   |===================             |
    3104.709     1117     990.5       52    SwPowerCap   |==================              |
    3154.953     1117     990.5       52    SwPowerCap   |==================              |
    3205.814     1170     990.0       52    SwPowerCap   |===================             |
    3256.955     1170     990.0       52    SwPowerCap   |===================             |
    3307.845     1155     989.1       52    SwPowerCap   |===================             |
    3358.951     1155     989.1       52    SwPowerCap   |===================             |
    3409.832     1147     988.6       52    SwPowerCap   |===================             |
    3460.925     1147     988.6       52    SwPowerCap   |===================             |
    3511.929     1192     987.7       52    SwPowerCap   |===================             |
    3563.003     1192     987.7       52    SwPowerCap   |===================             |
    3613.992     1177     985.7       52    SwPowerCap   |===================             |
    3665.032     1177     985.7       52    SwPowerCap   |===================             |
    3716.097     1207     986.3       53    SwPowerCap   |====================            |
    3767.052     1207     986.3       53    SwPowerCap   |====================            |
    3818.183     1125     984.3       53    SwPowerCap   |==================              |
    3869.313     1125     984.3       53    SwPowerCap   |==================              |
    3920.440     1162     985.1       53    SwPowerCap   |===================             |
    3971.381     1162     985.1       53    SwPowerCap   |===================             |
    4021.983     1110     985.5       53    SwPowerCap   |==================              |
    4072.845     1110     985.5       53    SwPowerCap   |==================              |
    4123.828     1147     985.5       53    SwPowerCap   |===================             |
Average Runtime: 837.984 us
Average Throughput: 1312.09 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4060.653 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3970 J (avg 977.8 W over window)
SM Clock: avg 1276.8 MHz sd 143.4 MHz min 1147 MHz max 1965 MHz
Power: avg 890.3 W min 214.8 W max 1014.04 W
Temp: avg 45.3 C min 31 C max 48 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.422     1965     214.8       31          none   |================================|
      54.411     1965     269.0       31          none   |================================|
     104.565     1965     269.0       31          none   |================================|
     155.548     1297     355.6       39    SwPowerCap   |=====================           |
     206.557     1297     355.6       39    SwPowerCap   |=====================           |
     257.530     1320     438.4       40    SwPowerCap   |=====================           |
     308.466     1320     438.4       40    SwPowerCap   |=====================           |
     359.429     1327     526.5       42    SwPowerCap   |======================          |
     410.453     1327     526.5       42    SwPowerCap   |======================          |
     461.518     1275     607.9       43    SwPowerCap   |=====================           |
     512.460     1275     607.9       43    SwPowerCap   |=====================           |
     563.543     1267     686.5       44    SwPowerCap   |=====================           |
     614.600     1267     686.5       44    SwPowerCap   |=====================           |
     665.632     1237     743.6       44    SwPowerCap   |====================            |
     716.722     1237     743.6       44    SwPowerCap   |====================            |
     767.774     1252     817.2       44    SwPowerCap   |====================            |
     818.811     1252     817.2       44    SwPowerCap   |====================            |
     869.771     1252     905.1       45    SwPowerCap   |====================            |
     920.895     1252     905.1       45    SwPowerCap   |====================            |
     971.815     1275     968.3       45    SwPowerCap   |=====================           |
    1022.533     1275     968.3       45    SwPowerCap   |=====================           |
    1073.338     1230    1014.0       45    SwPowerCap   |====================            |
    1124.378     1230    1014.0       45    SwPowerCap   |====================            |
    1175.147     1237    1000.1       45    SwPowerCap   |====================            |
    1225.275     1237    1000.1       45    SwPowerCap   |====================            |
    1276.026     1237     996.6       46    SwPowerCap   |====================            |
    1327.132     1237     996.6       46    SwPowerCap   |====================            |
    1377.965     1260     988.0       46    SwPowerCap   |=====================           |
    1428.082     1260     988.0       46    SwPowerCap   |=====================           |
    1478.957     1290     983.3       46    SwPowerCap   |=====================           |
    1529.242     1290     983.3       46    SwPowerCap   |=====================           |
    1580.141     1147     988.2       47    SwPowerCap   |===================             |
    1630.513     1147     988.2       47    SwPowerCap   |===================             |
    1681.418     1282     990.3       46    SwPowerCap   |=====================           |
    1731.815     1282     990.3       46    SwPowerCap   |=====================           |
    1782.692     1237     989.8       47    SwPowerCap   |====================            |
    1832.814     1237     989.8       47    SwPowerCap   |====================            |
    1883.815     1170     991.0       46    SwPowerCap   |===================             |
    1934.111     1170     991.0       46    SwPowerCap   |===================             |
    1984.990     1260     986.1       46    SwPowerCap   |=====================           |
    2035.606     1260     986.1       46    SwPowerCap   |=====================           |
    2086.441     1170     986.4       47    SwPowerCap   |===================             |
    2136.774     1170     986.4       47    SwPowerCap   |===================             |
    2187.604     1290     988.0       46    SwPowerCap   |=====================           |
    2237.754     1290     988.0       46    SwPowerCap   |=====================           |
    2288.568     1237     988.7       47    SwPowerCap   |====================            |
    2338.919     1237     988.7       47    SwPowerCap   |====================            |
    2389.736     1267     989.0       47    SwPowerCap   |=====================           |
    2439.920     1267     989.0       47    SwPowerCap   |=====================           |
    2490.747     1170     991.8       47    SwPowerCap   |===================             |
    2540.876     1170     991.8       47    SwPowerCap   |===================             |
    2591.804     1237     984.5       47    SwPowerCap   |====================            |
    2642.053     1237     984.5       47    SwPowerCap   |====================            |
    2692.973     1267     986.1       47    SwPowerCap   |=====================           |
    2743.510     1267     986.1       47    SwPowerCap   |=====================           |
    2794.476     1290     985.2       47    SwPowerCap   |=====================           |
    2845.001     1290     985.2       47    SwPowerCap   |=====================           |
    2895.871     1320     988.9       47    SwPowerCap   |=====================           |
    2946.464     1320     988.9       47    SwPowerCap   |=====================           |
    2997.395     1200     987.7       47    SwPowerCap   |====================            |
    3048.134     1200     987.7       47    SwPowerCap   |====================            |
    3098.973     1170     987.7       47    SwPowerCap   |===================             |
    3149.222     1170     987.7       47    SwPowerCap   |===================             |
    3200.017     1282     988.2       47    SwPowerCap   |=====================           |
    3250.281     1282     988.2       47    SwPowerCap   |=====================           |
    3301.071     1170     987.1       48    SwPowerCap   |===================             |
    3351.355     1282     987.1       48    SwPowerCap   |=====================           |
    3402.146     1282     986.5       47    SwPowerCap   |=====================           |
    3452.511     1252     986.5       47    SwPowerCap   |====================            |
    3503.433     1252     988.2       48    SwPowerCap   |====================            |
    3553.712     1170     987.9       48    SwPowerCap   |===================             |
    3604.610     1170     987.9       48    SwPowerCap   |===================             |
    3654.932     1237     987.7       47    SwPowerCap   |====================            |
    3705.894     1237     987.7       47    SwPowerCap   |====================            |
    3756.211     1260     989.0       48    SwPowerCap   |=====================           |
    3807.092     1260     989.0       48    SwPowerCap   |=====================           |
    3857.522     1327     986.0       48    SwPowerCap   |======================          |
    3908.410     1327     986.0       48    SwPowerCap   |======================          |
    3958.969     1260     989.7       48    SwPowerCap   |=====================           |
    4009.956     1260     989.7       48    SwPowerCap   |=====================           |
Average Runtime: 813.612 us
Average Throughput: 1351.4 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4178.559 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4164 J (avg 996.7 W over window)
SM Clock: avg 1227.7 MHz sd 121.0 MHz min 1125 MHz max 1965 MHz
Power: avg 899.5 W min 245.586 W max 1004.07 W
Temp: avg 47.0 C min 33 C max 49 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.278     1965     245.6       33          none   |================================|
      69.641     1965     245.6       33          none   |================================|
     120.503     1140     335.0       41    SwPowerCap   |===================             |
     170.713     1140     335.0       41    SwPowerCap   |===================             |
     221.599     1237     418.6       42    SwPowerCap   |====================            |
     271.885     1237     418.6       42    SwPowerCap   |====================            |
     322.781     1282     501.5       44    SwPowerCap   |=====================           |
     373.167     1282     501.5       44    SwPowerCap   |=====================           |
     424.081     1245     580.4       45    SwPowerCap   |====================            |
     474.387     1245     580.4       45    SwPowerCap   |====================            |
     525.327     1245     641.0       45    SwPowerCap   |====================            |
     575.508     1245     641.0       45    SwPowerCap   |====================            |
     626.383     1125     724.7       45    SwPowerCap   |==================              |
     676.512     1125     724.7       45    SwPowerCap   |==================              |
     727.361     1192     796.5       46    SwPowerCap   |===================             |
     777.513     1192     796.5       46    SwPowerCap   |===================             |
     828.342     1200     869.1       46    SwPowerCap   |====================            |
     878.536     1200     869.1       46    SwPowerCap   |====================            |
     929.365     1237     942.4       46    SwPowerCap   |====================            |
     979.597     1237     942.4       46    SwPowerCap   |====================            |
    1030.527     1222    1001.2       47    SwPowerCap   |====================            |
    1080.761     1222    1001.2       47    SwPowerCap   |====================            |
    1131.634     1200    1004.1       47    SwPowerCap   |====================            |
    1181.931     1200    1004.1       47    SwPowerCap   |====================            |
    1232.841     1200    1003.1       47    SwPowerCap   |====================            |
    1283.049     1200    1003.1       47    SwPowerCap   |====================            |
    1334.030     1230     996.5       47    SwPowerCap   |====================            |
    1384.169     1230     996.5       47    SwPowerCap   |====================            |
    1435.072     1162     994.2       47    SwPowerCap   |===================             |
    1485.232     1162     994.2       47    SwPowerCap   |===================             |
    1536.135     1200     990.1       47    SwPowerCap   |====================            |
    1587.243     1200     990.1       47    SwPowerCap   |====================            |
    1638.168     1222     992.8       47    SwPowerCap   |====================            |
    1689.300     1222     992.8       47    SwPowerCap   |====================            |
    1740.375     1162     995.4       48    SwPowerCap   |===================             |
    1790.474     1162     995.4       48    SwPowerCap   |===================             |
    1841.455     1237     996.6       48    SwPowerCap   |====================            |
    1891.558     1237     996.6       48    SwPowerCap   |====================            |
    1942.524     1222     995.7       48    SwPowerCap   |====================            |
    1993.608     1222     995.7       48    SwPowerCap   |====================            |
    2044.329     1237     995.1       48    SwPowerCap   |====================            |
    2095.376     1237     995.1       48    SwPowerCap   |====================            |
    2146.426     1200     993.5       48    SwPowerCap   |====================            |
    2197.349     1200     993.5       48    SwPowerCap   |====================            |
    2248.336     1222     991.9       48    SwPowerCap   |====================            |
    2299.231     1222     991.9       48    SwPowerCap   |====================            |
    2350.296     1162     991.9       48    SwPowerCap   |===================             |
    2401.230     1162     991.9       48    SwPowerCap   |===================             |
    2452.214     1222     991.3       48    SwPowerCap   |====================            |
    2503.147     1222     991.3       48    SwPowerCap   |====================            |
    2554.132     1230     992.2       48    SwPowerCap   |====================            |
    2605.169     1230     992.2       48    SwPowerCap   |====================            |
    2656.197     1162     992.5       48    SwPowerCap   |===================             |
    2707.187     1230     992.5       48    SwPowerCap   |====================            |
    2757.986     1230     990.6       48    SwPowerCap   |====================            |
    2808.977     1222     991.3       48    SwPowerCap   |====================            |
    2859.857     1222     991.3       48    SwPowerCap   |====================            |
    2910.783     1230     992.3       48    SwPowerCap   |====================            |
    2961.736     1230     992.3       48    SwPowerCap   |====================            |
    3012.116     1162     992.4       49    SwPowerCap   |===================             |
    3062.224     1162     992.4       49    SwPowerCap   |===================             |
    3113.076     1237     992.8       49    SwPowerCap   |====================            |
    3164.080     1237     992.8       49    SwPowerCap   |====================            |
    3214.890     1200     994.3       49    SwPowerCap   |====================            |
    3265.969     1200     994.3       49    SwPowerCap   |====================            |
    3316.667     1237     994.1       49    SwPowerCap   |====================            |
    3367.759     1237     994.1       49    SwPowerCap   |====================            |
    3418.517     1200     993.7       49    SwPowerCap   |====================            |
    3469.591     1200     993.7       49    SwPowerCap   |====================            |
    3520.305     1200     993.2       49    SwPowerCap   |====================            |
    3571.409     1200     993.2       49    SwPowerCap   |====================            |
    3622.121     1162     994.4       49    SwPowerCap   |===================             |
    3673.175     1162     994.4       49    SwPowerCap   |===================             |
    3723.862     1237     994.6       49    SwPowerCap   |====================            |
    3773.957     1237     994.6       49    SwPowerCap   |====================            |
    3824.719     1222     994.0       49    SwPowerCap   |====================            |
    3874.996     1222     994.0       49    SwPowerCap   |====================            |
    3925.845     1237     994.2       49    SwPowerCap   |====================            |
    3976.105     1237     994.2       49    SwPowerCap   |====================            |
    4026.909     1200     993.6       49    SwPowerCap   |====================            |
    4077.025     1200     993.6       49    SwPowerCap   |====================            |
    4127.937     1162     994.4       49    SwPowerCap   |===================             |
Average Runtime: 836.734 us
Average Throughput: 1314.05 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4220.653 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4142 J (avg 981.4 W over window)
SM Clock: avg 1241.8 MHz sd 143.5 MHz min 1155 MHz max 1965 MHz
Power: avg 889.7 W min 204.216 W max 1018.19 W
Temp: avg 43.0 C min 28 C max 45 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.312     1965     204.2       28          none   |================================|
      54.979     1965     225.2       35          none   |================================|
     106.074     1965     225.2       35          none   |================================|
     156.191     1192     320.9       37          none   |===================             |
     206.415     1192     320.9       37          none   |===================             |
     257.519     1252     404.9       39    SwPowerCap   |====================            |
     308.557     1252     404.9       39    SwPowerCap   |====================            |
     358.685     1267     489.7       40    SwPowerCap   |=====================           |
     409.746     1267     489.7       40    SwPowerCap   |=====================           |
     460.770     1252     573.1       41    SwPowerCap   |====================            |
     511.849     1252     573.1       41    SwPowerCap   |====================            |
     562.835     1297     655.4       41    SwPowerCap   |=====================           |
     613.903     1297     655.4       41    SwPowerCap   |=====================           |
     664.804     1215     718.5       42    SwPowerCap   |====================            |
     714.919     1215     718.5       42    SwPowerCap   |====================            |
     765.849     1222     807.7       42    SwPowerCap   |====================            |
     816.847     1222     807.7       42    SwPowerCap   |====================            |
     867.890     1200     883.3       42    SwPowerCap   |====================            |
     918.846     1200     883.3       42    SwPowerCap   |====================            |
     968.947     1207     959.3       43    SwPowerCap   |====================            |
    1019.867     1207     959.3       43    SwPowerCap   |====================            |
    1070.919     1177    1018.2       43    SwPowerCap   |===================             |
    1121.850     1177    1018.2       43    SwPowerCap   |===================             |
    1172.883     1245    1004.5       43    SwPowerCap   |====================            |
    1222.969     1245    1004.5       43    SwPowerCap   |====================            |
    1273.027     1222    1004.2       43    SwPowerCap   |====================            |
    1323.214     1222    1004.2       43    SwPowerCap   |====================            |
    1374.236     1222     995.5       43    SwPowerCap   |====================            |
    1424.351     1222     995.5       43    SwPowerCap   |====================            |
    1475.404     1230     995.9       43    SwPowerCap   |====================            |
    1526.487     1230     995.9       43    SwPowerCap   |====================            |
    1577.556     1155     991.3       43    SwPowerCap   |===================             |
    1628.546     1155     991.3       43    SwPowerCap   |===================             |
    1679.573     1260     995.7       44    SwPowerCap   |=====================           |
    1730.563     1260     995.7       44    SwPowerCap   |=====================           |
    1781.638     1192     998.1       44    SwPowerCap   |===================             |
    1832.745     1192     998.1       44    SwPowerCap   |===================             |
    1882.879     1192     996.2       44    SwPowerCap   |===================             |
    1933.115     1207     996.2       44    SwPowerCap   |====================            |
    1983.183     1207     994.2       44    SwPowerCap   |====================            |
    2033.246     1252     994.2       44    SwPowerCap   |====================            |
    2084.085     1252     993.1       44    SwPowerCap   |====================            |
    2135.155     1155     993.3       44    SwPowerCap   |===================             |
    2186.148     1155     993.3       44    SwPowerCap   |===================             |
    2237.277     1192     990.5       44    SwPowerCap   |===================             |
    2288.334     1192     990.5       44    SwPowerCap   |===================             |
    2339.211     1230     991.7       44    SwPowerCap   |====================            |
    2390.174     1230     991.7       44    SwPowerCap   |====================            |
    2441.135     1155     988.6       44    SwPowerCap   |===================             |
    2492.245     1155     988.6       44    SwPowerCap   |===================             |
    2543.104     1207     988.7       44    SwPowerCap   |====================            |
    2594.134     1207     988.7       44    SwPowerCap   |====================            |
    2645.068     1207     990.0       44    SwPowerCap   |====================            |
    2695.922     1207     990.0       44    SwPowerCap   |====================            |
    2746.846     1200     987.8       44    SwPowerCap   |====================            |
    2797.640     1200     987.8       44    SwPowerCap   |====================            |
    2848.567     1207     988.7       44    SwPowerCap   |====================            |
    2899.296     1207     988.7       44    SwPowerCap   |====================            |
    2950.181     1207     988.8       44    SwPowerCap   |====================            |
    3001.048     1207     988.8       44    SwPowerCap   |====================            |
    3052.097     1192     990.2       44    SwPowerCap   |===================             |
    3103.049     1192     990.2       44    SwPowerCap   |===================             |
    3154.059     1230     988.5       45    SwPowerCap   |====================            |
    3204.260     1230     988.5       45    SwPowerCap   |====================            |
    3255.177     1252     988.9       45    SwPowerCap   |====================            |
    3306.152     1252     988.9       45    SwPowerCap   |====================            |
    3357.023     1275     989.1       45    SwPowerCap   |=====================           |
    3408.015     1275     989.1       45    SwPowerCap   |=====================           |
    3458.904     1207     989.7       45    SwPowerCap   |====================            |
    3509.820     1207     989.7       45    SwPowerCap   |====================            |
    3560.707     1207     990.7       45    SwPowerCap   |====================            |
    3611.471     1207     990.7       45    SwPowerCap   |====================            |
    3662.441     1200     989.6       45    SwPowerCap   |====================            |
    3713.154     1200     989.6       45    SwPowerCap   |====================            |
    3764.047     1207     989.2       45    SwPowerCap   |====================            |
    3814.639     1207     989.2       45    SwPowerCap   |====================            |
    3865.748     1230     988.3       45    SwPowerCap   |====================            |
    3916.533     1230     988.3       45    SwPowerCap   |====================            |
    3966.620     1170     991.5       45    SwPowerCap   |===================             |
    4016.826     1170     991.5       45    SwPowerCap   |===================             |
    4067.905     1192     991.8       45    SwPowerCap   |===================             |
    4118.702     1192     991.8       45    SwPowerCap   |===================             |
    4169.749     1207     992.2       45    SwPowerCap   |====================            |
Average Runtime: 839.524 us
Average Throughput: 1309.68 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4153.359 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4084 J (avg 983.5 W over window)
SM Clock: avg 1263.5 MHz sd 119.1 MHz min 1095 MHz max 1965 MHz
Power: avg 899.5 W min 238.205 W max 1013.8 W
Temp: avg 45.2 C min 30 C max 48 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.358     1965     238.2       30          none   |================================|
      88.856     1965     238.2       30          none   |================================|
     140.015     1365     342.4       38    SwPowerCap   |======================          |
     191.047     1365     342.4       38    SwPowerCap   |======================          |
     242.154     1290     420.4       40    SwPowerCap   |=====================           |
     293.155     1290     420.4       40    SwPowerCap   |=====================           |
     343.394     1267     501.0       41    SwPowerCap   |=====================           |
     393.643     1267     501.0       41    SwPowerCap   |=====================           |
     444.808     1282     581.5       42    SwPowerCap   |=====================           |
     494.911     1282     581.5       42    SwPowerCap   |=====================           |
     545.947     1095     656.1       43    SwPowerCap   |==================              |
     596.088     1095     656.1       43    SwPowerCap   |==================              |
     647.005     1252     726.3       43    SwPowerCap   |====================            |
     697.997     1252     726.3       43    SwPowerCap   |====================            |
     749.036     1237     801.3       44    SwPowerCap   |====================            |
     800.006     1237     801.3       44    SwPowerCap   |====================            |
     851.084     1230     876.6       44    SwPowerCap   |====================            |
     902.092     1230     876.6       44    SwPowerCap   |====================            |
     952.218     1290     953.5       45    SwPowerCap   |=====================           |
    1003.014     1290     953.5       45    SwPowerCap   |=====================           |
    1054.108     1237    1013.8       45    SwPowerCap   |====================            |
    1105.193     1237    1013.8       45    SwPowerCap   |====================            |
    1156.223     1230    1005.4       45    SwPowerCap   |====================            |
    1207.211     1230    1005.4       45    SwPowerCap   |====================            |
    1258.195     1245     998.3       45    SwPowerCap   |====================            |
    1309.275     1245     998.3       45    SwPowerCap   |====================            |
    1360.300     1207     995.2       46    SwPowerCap   |====================            |
    1411.313     1207     995.2       46    SwPowerCap   |====================            |
    1462.244     1312     988.8       46    SwPowerCap   |=====================           |
    1513.231     1312     988.8       46    SwPowerCap   |=====================           |
    1564.268     1185     993.7       46    SwPowerCap   |===================             |
    1615.185     1185     993.7       46    SwPowerCap   |===================             |
    1666.250     1260     997.3       46    SwPowerCap   |=====================           |
    1717.236     1260     997.3       46    SwPowerCap   |=====================           |
    1768.297     1275     998.5       46    SwPowerCap   |=====================           |
    1819.350     1275     998.5       46    SwPowerCap   |=====================           |
    1870.419     1245     996.6       46    SwPowerCap   |====================            |
    1921.492     1245     996.6       46    SwPowerCap   |====================            |
    1971.611     1245     995.7       46    SwPowerCap   |====================            |
    2021.980     1245     995.7       46    SwPowerCap   |====================            |
    2073.008     1245     993.5       46    SwPowerCap   |====================            |
    2124.143     1245     993.5       46    SwPowerCap   |====================            |
    2175.131     1185     992.2       46    SwPowerCap   |===================             |
    2226.213     1260     992.2       46    SwPowerCap   |=====================           |
    2277.324     1260     994.8       46    SwPowerCap   |=====================           |
    2328.406     1237     994.2       46    SwPowerCap   |====================            |
    2378.527     1237     994.2       46    SwPowerCap   |====================            |
    2429.668     1245     994.6       46    SwPowerCap   |====================            |
    2479.769     1245     994.6       46    SwPowerCap   |====================            |
    2529.899     1230     989.1       47    SwPowerCap   |====================            |
    2580.887     1230     989.1       47    SwPowerCap   |====================            |
    2632.000     1237     990.1       47    SwPowerCap   |====================            |
    2682.103     1237     990.1       47    SwPowerCap   |====================            |
    2733.208     1267     990.3       47    SwPowerCap   |=====================           |
    2783.433     1267     990.3       47    SwPowerCap   |=====================           |
    2834.550     1245     989.8       47    SwPowerCap   |====================            |
    2884.661     1245     989.8       47    SwPowerCap   |====================            |
    2935.806     1185     991.8       47    SwPowerCap   |===================             |
    2985.921     1185     991.8       47    SwPowerCap   |===================             |
    3036.650     1282     990.8       47    SwPowerCap   |=====================           |
    3087.640     1282     990.8       47    SwPowerCap   |=====================           |
    3138.714     1305     995.6       48    SwPowerCap   |=====================           |
    3189.730     1305     995.6       48    SwPowerCap   |=====================           |
    3240.652     1252     994.5       48    SwPowerCap   |====================            |
    3291.688     1252     994.5       48    SwPowerCap   |====================            |
    3342.678     1245     992.2       47    SwPowerCap   |====================            |
    3393.743     1245     992.2       47    SwPowerCap   |====================            |
    3444.640     1237     992.0       47    SwPowerCap   |====================            |
    3495.713     1237     992.0       47    SwPowerCap   |====================            |
    3546.497     1185     993.4       47    SwPowerCap   |===================             |
    3597.646     1185     993.4       47    SwPowerCap   |===================             |
    3648.402     1215     995.3       47    SwPowerCap   |====================            |
    3698.516     1215     995.3       47    SwPowerCap   |====================            |
    3749.329     1245     993.4       47    SwPowerCap   |====================            |
    3799.428     1245     993.4       47    SwPowerCap   |====================            |
    3850.286     1245     993.4       47    SwPowerCap   |====================            |
    3900.401     1245     993.4       47    SwPowerCap   |====================            |
    3951.284     1252     992.8       48    SwPowerCap   |====================            |
    4001.446     1252     992.8       48    SwPowerCap   |====================            |
    4051.980     1252     993.7       48    SwPowerCap   |====================            |
    4102.165     1252     993.7       48    SwPowerCap   |====================            |
Average Runtime: 831.513 us
Average Throughput: 1322.3 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4176.368 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4148 J (avg 993.4 W over window)
SM Clock: avg 1204.5 MHz sd 106.7 MHz min 1087 MHz max 1965 MHz
Power: avg 893.6 W min 204.309 W max 999.297 W
Temp: avg 44.1 C min 28 C max 47 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.227     1965     204.3       28          none   |================================|
      75.981     1455     265.1       29          none   |========================        |
     126.318     1455     265.1       29          none   |========================        |
     177.198     1237     346.4       37    SwPowerCap   |====================            |
     227.432     1237     346.4       37    SwPowerCap   |====================            |
     278.343     1350     432.2       39    SwPowerCap   |======================          |
     328.475     1350     432.2       39    SwPowerCap   |======================          |
     379.361     1267     518.6       41    SwPowerCap   |=====================           |
     429.660     1267     518.6       41    SwPowerCap   |=====================           |
     480.431     1267     598.5       42    SwPowerCap   |=====================           |
     530.633     1267     598.5       42    SwPowerCap   |=====================           |
     581.439     1222     673.8       42    SwPowerCap   |====================            |
     631.636     1222     673.8       42    SwPowerCap   |====================            |
     682.422     1267     753.5       43    SwPowerCap   |=====================           |
     732.659     1267     753.5       43    SwPowerCap   |=====================           |
     783.511     1267     827.6       43    SwPowerCap   |=====================           |
     833.738     1267     827.6       43    SwPowerCap   |=====================           |
     884.645     1170     906.8       44    SwPowerCap   |===================             |
     935.044     1170     906.8       44    SwPowerCap   |===================             |
     985.873     1147     980.2       44    SwPowerCap   |===================             |
    1036.107     1147     980.2       44    SwPowerCap   |===================             |
    1087.002     1147     999.3       44    SwPowerCap   |===================             |
    1137.223     1147     999.3       44    SwPowerCap   |===================             |
    1188.128     1147     997.2       44    SwPowerCap   |===================             |
    1238.289     1147     997.2       44    SwPowerCap   |===================             |
    1289.143     1245     991.8       44    SwPowerCap   |====================            |
    1339.415     1245     991.8       44    SwPowerCap   |====================            |
    1390.199     1147     988.5       45    SwPowerCap   |===================             |
    1440.455     1147     988.5       45    SwPowerCap   |===================             |
    1491.290     1192     985.3       44    SwPowerCap   |===================             |
    1541.600     1192     985.3       44    SwPowerCap   |===================             |
    1592.381     1192     990.0       45    SwPowerCap   |===================             |
    1642.682     1192     990.0       45    SwPowerCap   |===================             |
    1693.544     1170     989.8       45    SwPowerCap   |===================             |
    1743.759     1170     989.8       45    SwPowerCap   |===================             |
    1794.694     1170     992.7       45    SwPowerCap   |===================             |
    1845.794     1170     992.7       45    SwPowerCap   |===================             |
    1896.682     1200     988.0       45    SwPowerCap   |====================            |
    1946.786     1200     988.0       45    SwPowerCap   |====================            |
    1997.719     1162     987.9       45    SwPowerCap   |===================             |
    2048.008     1162     987.9       45    SwPowerCap   |===================             |
    2098.940     1215     990.7       45    SwPowerCap   |====================            |
    2149.322     1215     990.7       45    SwPowerCap   |====================            |
    2200.293     1215     991.8       46    SwPowerCap   |====================            |
    2250.701     1215     991.8       46    SwPowerCap   |====================            |
    2301.707     1207     991.4       46    SwPowerCap   |====================            |
    2351.929     1207     991.4       46    SwPowerCap   |====================            |
    2402.840     1200     990.6       46    SwPowerCap   |====================            |
    2453.942     1200     990.6       46    SwPowerCap   |====================            |
    2504.727     1162     989.4       46    SwPowerCap   |===================             |
    2555.854     1162     989.4       46    SwPowerCap   |===================             |
    2606.658     1207     991.0       45    SwPowerCap   |====================            |
    2656.798     1207     991.0       45    SwPowerCap   |====================            |
    2707.602     1170     991.0       46    SwPowerCap   |===================             |
    2757.883     1170     991.0       46    SwPowerCap   |===================             |
    2808.620     1155     991.9       46    SwPowerCap   |===================             |
    2858.898     1155     991.9       46    SwPowerCap   |===================             |
    2909.739     1170     991.9       46    SwPowerCap   |===================             |
    2960.090     1170     991.9       46    SwPowerCap   |===================             |
    3011.036     1155     992.4       46    SwPowerCap   |===================             |
    3061.147     1155     992.4       46    SwPowerCap   |===================             |
    3112.046     1170     992.4       46    SwPowerCap   |===================             |
    3163.156     1170     992.4       46    SwPowerCap   |===================             |
    3214.009     1102     990.2       46    SwPowerCap   |==================              |
    3265.115     1102     990.2       46    SwPowerCap   |==================              |
    3316.018     1117     990.1       46    SwPowerCap   |==================              |
    3366.156     1117     990.1       46    SwPowerCap   |==================              |
    3417.085     1170     989.6       46    SwPowerCap   |===================             |
    3467.394     1170     989.6       46    SwPowerCap   |===================             |
    3518.297     1207     992.2       46    SwPowerCap   |====================            |
    3568.648     1207     992.2       46    SwPowerCap   |====================            |
    3619.534     1170     990.1       46    SwPowerCap   |===================             |
    3669.795     1170     990.1       46    SwPowerCap   |===================             |
    3720.598     1207     994.1       47    SwPowerCap   |====================            |
    3770.775     1207     994.1       47    SwPowerCap   |====================            |
    3821.540     1087     991.3       46    SwPowerCap   |==================              |
    3872.676     1087     991.3       46    SwPowerCap   |==================              |
    3923.468     1207     990.4       47    SwPowerCap   |====================            |
    3974.498     1207     990.4       47    SwPowerCap   |====================            |
    4024.779     1102     994.3       46    SwPowerCap   |==================              |
    4075.024     1102     994.3       46    SwPowerCap   |==================              |
    4125.812     1170     993.0       46    SwPowerCap   |===================             |
Average Runtime: 833.347 us
Average Throughput: 1319.39 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4180.627 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4141 J (avg 990.7 W over window)
SM Clock: avg 1251.4 MHz sd 119.8 MHz min 1042 MHz max 1965 MHz
Power: avg 888.9 W min 220.063 W max 1004.5 W
Temp: avg 49.0 C min 34 C max 51 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.649     1965     220.1       34          none   |================================|
      56.316     1965     220.1       34          none   |================================|
     107.177     1335     295.2       41    SwPowerCap   |======================          |
     157.344     1335     295.2       41    SwPowerCap   |======================          |
     208.238     1252     393.7       43    SwPowerCap   |====================            |
     258.347     1252     393.7       43    SwPowerCap   |====================            |
     309.276     1282     462.5       44    SwPowerCap   |=====================           |
     359.421     1282     462.5       44    SwPowerCap   |=====================           |
     410.342     1260     544.0       46    SwPowerCap   |=====================           |
     460.483     1260     544.0       46    SwPowerCap   |=====================           |
     511.258     1275     631.5       47    SwPowerCap   |=====================           |
     561.372     1275     631.5       47    SwPowerCap   |=====================           |
     612.053     1042     699.0       47    SwPowerCap   |=================               |
     662.164     1042     699.0       47    SwPowerCap   |=================               |
     712.961     1252     773.0       48    SwPowerCap   |====================            |
     764.105     1252     773.0       48    SwPowerCap   |====================            |
     814.873     1222     844.0       48    SwPowerCap   |====================            |
     865.944     1222     844.0       48    SwPowerCap   |====================            |
     916.754     1237     918.0       48    SwPowerCap   |====================            |
     967.831     1237     918.0       48    SwPowerCap   |====================            |
    1018.526     1252     994.1       49    SwPowerCap   |====================            |
    1068.662     1252     994.1       49    SwPowerCap   |====================            |
    1119.450     1237    1004.5       49    SwPowerCap   |====================            |
    1170.518     1237    1004.5       49    SwPowerCap   |====================            |
    1221.328     1245     997.7       49    SwPowerCap   |====================            |
    1272.415     1245     997.7       49    SwPowerCap   |====================            |
    1323.332     1222     996.0       49    SwPowerCap   |====================            |
    1374.314     1222     996.0       49    SwPowerCap   |====================            |
    1425.318     1245     989.6       49    SwPowerCap   |====================            |
    1476.246     1245     989.6       49    SwPowerCap   |====================            |
    1527.248     1245     985.5       50    SwPowerCap   |====================            |
    1578.153     1245     985.5       50    SwPowerCap   |====================            |
    1629.174     1222     989.9       50    SwPowerCap   |====================            |
    1680.119     1222     989.9       50    SwPowerCap   |====================            |
    1731.150     1237     992.0       50    SwPowerCap   |====================            |
    1782.148     1237     992.0       50    SwPowerCap   |====================            |
    1833.110     1192     993.2       50    SwPowerCap   |===================             |
    1884.192     1192     993.2       50    SwPowerCap   |===================             |
    1935.110     1260     994.3       50    SwPowerCap   |=====================           |
    1986.181     1260     994.3       50    SwPowerCap   |=====================           |
    2036.604     1245     991.0       50    SwPowerCap   |====================            |
    2087.694     1245     991.0       50    SwPowerCap   |====================            |
    2138.814     1222     988.8       50    SwPowerCap   |====================            |
    2189.907     1222     988.8       50    SwPowerCap   |====================            |
    2241.021     1245     989.1       50    SwPowerCap   |====================            |
    2292.033     1245     989.6       50    SwPowerCap   |====================            |
    2343.052     1245     989.6       50    SwPowerCap   |====================            |
    2394.033     1192     990.7       51    SwPowerCap   |===================             |
    2445.062     1192     990.7       51    SwPowerCap   |===================             |
    2496.126     1245     989.7       51    SwPowerCap   |====================            |
    2547.118     1245     989.7       51    SwPowerCap   |====================            |
    2598.225     1245     986.8       51    SwPowerCap   |====================            |
    2649.188     1245     986.8       51    SwPowerCap   |====================            |
    2700.329     1245     985.8       51    SwPowerCap   |====================            |
    2751.304     1245     985.8       51    SwPowerCap   |====================            |
    2802.425     1245     986.1       51    SwPowerCap   |====================            |
    2853.487     1245     986.1       51    SwPowerCap   |====================            |
    2904.622     1192     984.8       51    SwPowerCap   |===================             |
    2955.691     1192     984.8       51    SwPowerCap   |===================             |
    3006.455     1245     985.0       51    SwPowerCap   |====================            |
    3057.588     1245     985.0       51    SwPowerCap   |====================            |
    3108.598     1222     985.5       51    SwPowerCap   |====================            |
    3159.613     1222     985.5       51    SwPowerCap   |====================            |
    3210.578     1260     986.9       51    SwPowerCap   |=====================           |
    3261.594     1260     986.9       51    SwPowerCap   |=====================           |
    3312.668     1222     985.4       51    SwPowerCap   |====================            |
    3363.649     1222     985.4       51    SwPowerCap   |====================            |
    3414.723     1192     985.2       51    SwPowerCap   |===================             |
    3465.697     1192     985.2       51    SwPowerCap   |===================             |
    3516.780     1222     985.5       51    SwPowerCap   |====================            |
    3567.819     1222     985.5       51    SwPowerCap   |====================            |
    3618.914     1192     985.8       51    SwPowerCap   |===================             |
    3670.045     1192     985.8       51    SwPowerCap   |===================             |
    3721.193     1260     987.3       51    SwPowerCap   |=====================           |
    3772.258     1260     987.3       51    SwPowerCap   |=====================           |
    3823.234     1245     986.7       51    SwPowerCap   |====================            |
    3874.373     1245     986.7       51    SwPowerCap   |====================            |
    3925.296     1222     986.7       51    SwPowerCap   |====================            |
    3976.332     1222     986.7       51    SwPowerCap   |====================            |
    4027.286     1237     987.1       51    SwPowerCap   |====================            |
    4078.354     1237     987.1       51    SwPowerCap   |====================            |
    4129.493     1222     986.6       51    SwPowerCap   |====================            |
Average Runtime: 835.307 us
Average Throughput: 1316.3 TFLOP/s
```

</details>

### 16384x4096x16384

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4151.872 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4079 J (avg 982.5 W over window)
SM Clock: avg 1259.9 MHz sd 140.8 MHz min 1080 MHz max 1965 MHz
Power: avg 894.6 W min 219.985 W max 1018.69 W
Temp: avg 57.7 C min 43 C max 60 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.657     1965     220.0       43          none   |================================|
      54.427     1965     220.0       43          none   |================================|
     105.198     1965     264.9       51          none   |================================|
     155.320     1207     264.9       51          none   |====================            |
     206.183     1207     349.9       52    SwPowerCap   |====================            |
     256.401     1222     431.8       54    SwPowerCap   |====================            |
     307.250     1222     431.8       54    SwPowerCap   |====================            |
     357.619     1267     509.6       55    SwPowerCap   |=====================           |
     408.490     1267     509.6       55    SwPowerCap   |=====================           |
     458.607     1260     600.9       56    SwPowerCap   |=====================           |
     509.526     1260     600.9       56    SwPowerCap   |=====================           |
     560.005     1282     685.3       56    SwPowerCap   |=====================           |
     610.858     1282     685.3       56    SwPowerCap   |=====================           |
     661.259     1080     759.6       56    SwPowerCap   |==================              |
     712.136     1080     759.6       56    SwPowerCap   |==================              |
     762.304     1237     831.8       57    SwPowerCap   |====================            |
     813.164     1237     831.8       57    SwPowerCap   |====================            |
     863.299     1215     903.8       57    SwPowerCap   |====================            |
     914.050     1215     903.8       57    SwPowerCap   |====================            |
     964.186     1200     977.6       57    SwPowerCap   |====================            |
    1014.463     1200     977.6       57    SwPowerCap   |====================            |
    1064.602     1252    1018.7       58    SwPowerCap   |====================            |
    1115.413     1252    1018.7       58    SwPowerCap   |====================            |
    1165.621     1237    1006.9       58    SwPowerCap   |====================            |
    1216.490     1237    1006.9       58    SwPowerCap   |====================            |
    1266.880     1237    1004.5       58    SwPowerCap   |====================            |
    1317.807     1237    1004.5       58    SwPowerCap   |====================            |
    1368.088     1237     998.6       58    SwPowerCap   |====================            |
    1419.012     1237     998.6       58    SwPowerCap   |====================            |
    1469.307     1252     996.8       58    SwPowerCap   |====================            |
    1520.161     1252     996.8       58    SwPowerCap   |====================            |
    1570.527     1237     987.2       58    SwPowerCap   |====================            |
    1621.398     1237     987.2       58    SwPowerCap   |====================            |
    1671.557     1237     990.6       58    SwPowerCap   |====================            |
    1722.396     1237     990.6       58    SwPowerCap   |====================            |
    1772.648     1230     993.3       58    SwPowerCap   |====================            |
    1823.488     1230     993.3       58    SwPowerCap   |====================            |
    1873.749     1237     993.8       58    SwPowerCap   |====================            |
    1924.605     1237     993.8       58    SwPowerCap   |====================            |
    1974.717     1237     992.6       59    SwPowerCap   |====================            |
    2025.199     1237     992.6       59    SwPowerCap   |====================            |
    2075.612     1237     992.5       59    SwPowerCap   |====================            |
    2126.536     1237     992.5       59    SwPowerCap   |====================            |
    2176.863     1260     993.5       59    SwPowerCap   |=====================           |
    2227.757     1260     993.5       59    SwPowerCap   |=====================           |
    2278.003     1260     992.5       59    SwPowerCap   |=====================           |
    2328.957     1260     992.5       59    SwPowerCap   |=====================           |
    2379.366     1237     990.8       59    SwPowerCap   |====================            |
    2430.294     1237     990.8       59    SwPowerCap   |====================            |
    2480.555     1237     989.9       59    SwPowerCap   |====================            |
    2531.438     1237     989.9       59    SwPowerCap   |====================            |
    2581.620     1237     990.8       59    SwPowerCap   |====================            |
    2632.430     1237     990.8       59    SwPowerCap   |====================            |
    2682.573     1237     990.1       59    SwPowerCap   |====================            |
    2733.342     1237     990.1       59    SwPowerCap   |====================            |
    2784.490     1237     988.6       59    SwPowerCap   |====================            |
    2835.243     1237     988.6       59    SwPowerCap   |====================            |
    2885.504     1162     989.5       59    SwPowerCap   |===================             |
    2936.277     1162     989.5       59    SwPowerCap   |===================             |
    2986.485     1237     989.3       59    SwPowerCap   |====================            |
    3036.880     1237     989.3       59    SwPowerCap   |====================            |
    3087.323     1237     989.5       59    SwPowerCap   |====================            |
    3138.226     1237     989.5       59    SwPowerCap   |====================            |
    3188.466     1237     989.4       59    SwPowerCap   |====================            |
    3239.378     1237     989.4       59    SwPowerCap   |====================            |
    3289.701     1222     991.3       60    SwPowerCap   |====================            |
    3340.611     1222     991.3       60    SwPowerCap   |====================            |
    3390.834     1237     992.6       60    SwPowerCap   |====================            |
    3441.707     1237     992.6       60    SwPowerCap   |====================            |
    3491.987     1237     993.8       60    SwPowerCap   |====================            |
    3542.858     1237     993.8       60    SwPowerCap   |====================            |
    3593.063     1237     994.4       60    SwPowerCap   |====================            |
    3643.871     1237     994.4       60    SwPowerCap   |====================            |
    3694.041     1252     994.7       60    SwPowerCap   |====================            |
    3744.844     1252     994.7       60    SwPowerCap   |====================            |
    3796.001     1237     994.6       60    SwPowerCap   |====================            |
    3846.784     1237     994.6       60    SwPowerCap   |====================            |
    3897.879     1252     995.6       60    SwPowerCap   |====================            |
    3948.643     1252     995.6       60    SwPowerCap   |====================            |
    3999.719     1237     994.7       60    SwPowerCap   |====================            |
    4050.585     1237     994.7       60    SwPowerCap   |====================            |
    4100.730     1237     994.3       60    SwPowerCap   |====================            |
Average Runtime: 1661.58 us
Average Throughput: 1323.45 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4253.918 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4244 J (avg 997.9 W over window)
SM Clock: avg 1146.5 MHz sd 136.6 MHz min 982 MHz max 1965 MHz
Power: avg 902.1 W min 221.586 W max 1015.06 W
Temp: avg 51.7 C min 37 C max 54 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.512     1965     221.6       37          none   |================================|
      70.114     1965     237.3       37          none   |================================|
     121.333     1327     338.7       44          none   |======================          |
     172.883     1327     338.7       44          none   |======================          |
     223.334     1222     417.7       47    SwPowerCap   |====================            |
     273.996     1222     417.7       47    SwPowerCap   |====================            |
     324.729     1057     497.1       48    SwPowerCap   |=================               |
     376.024     1057     497.1       48    SwPowerCap   |=================               |
     427.361     1170     570.8       49    SwPowerCap   |===================             |
     478.880     1170     570.8       49    SwPowerCap   |===================             |
     529.591      982     660.8       50    SwPowerCap   |================                |
     580.454      982     660.8       50    SwPowerCap   |================                |
     631.030     1125     733.8       50    SwPowerCap   |==================              |
     681.734     1125     733.8       50    SwPowerCap   |==================              |
     732.106     1140     807.6       51    SwPowerCap   |===================             |
     783.117     1140     807.6       51    SwPowerCap   |===================             |
     834.192     1140     867.5       51    SwPowerCap   |===================             |
     885.391     1140     867.5       51    SwPowerCap   |===================             |
     935.684     1162     958.0       52    SwPowerCap   |===================             |
     985.954     1162     958.0       52    SwPowerCap   |===================             |
    1036.726     1147    1015.1       52    SwPowerCap   |===================             |
    1087.210     1147    1015.1       52    SwPowerCap   |===================             |
    1138.491     1132    1005.7       52    SwPowerCap   |==================              |
    1189.954     1132    1005.7       52    SwPowerCap   |==================              |
    1240.949     1065    1000.2       52    SwPowerCap   |=================               |
    1291.794     1065    1000.2       52    SwPowerCap   |=================               |
    1342.731     1117     993.9       52    SwPowerCap   |==================              |
    1393.757     1117     993.9       52    SwPowerCap   |==================              |
    1444.857     1117     989.5       52    SwPowerCap   |==================              |
    1496.070     1117     989.5       52    SwPowerCap   |==================              |
    1547.253     1117     993.0       52    SwPowerCap   |==================              |
    1598.700     1117     993.0       52    SwPowerCap   |==================              |
    1649.493     1117     994.7       52    SwPowerCap   |==================              |
    1700.815     1117     994.7       52    SwPowerCap   |==================              |
    1752.248     1110     995.5       52    SwPowerCap   |==================              |
    1803.054     1110     995.5       52    SwPowerCap   |==================              |
    1854.580     1117     994.6       53    SwPowerCap   |==================              |
    1905.392     1117     994.6       53    SwPowerCap   |==================              |
    1956.717     1140     994.2       53    SwPowerCap   |===================             |
    2008.056     1140     994.2       53    SwPowerCap   |===================             |
    2059.348     1110     993.6       53    SwPowerCap   |==================              |
    2110.319     1117     993.6       53    SwPowerCap   |==================              |
    2161.234     1117     992.3       53    SwPowerCap   |==================              |
    2212.202     1147     995.9       53    SwPowerCap   |===================             |
    2263.091     1147     995.9       53    SwPowerCap   |===================             |
    2314.327     1117     994.1       53    SwPowerCap   |==================              |
    2365.114     1117     994.1       53    SwPowerCap   |==================              |
    2416.318     1110     994.2       53    SwPowerCap   |==================              |
    2467.635     1110     994.2       53    SwPowerCap   |==================              |
    2519.308     1117     994.3       53    SwPowerCap   |==================              |
    2570.290     1117     994.3       53    SwPowerCap   |==================              |
    2620.908     1117     993.8       53    SwPowerCap   |==================              |
    2672.112     1117     993.8       53    SwPowerCap   |==================              |
    2723.724     1117     994.3       53    SwPowerCap   |==================              |
    2775.413     1117     994.3       53    SwPowerCap   |==================              |
    2826.192     1117     994.4       53    SwPowerCap   |==================              |
    2876.818     1117     994.4       53    SwPowerCap   |==================              |
    2928.669     1117     993.3       53    SwPowerCap   |==================              |
    2979.908     1117     993.3       53    SwPowerCap   |==================              |
    3030.969     1117     994.9       53    SwPowerCap   |==================              |
    3081.769     1117     994.9       53    SwPowerCap   |==================              |
    3132.267     1117     994.8       53    SwPowerCap   |==================              |
    3183.262     1117     994.8       53    SwPowerCap   |==================              |
    3233.756     1117     992.2       53    SwPowerCap   |==================              |
    3284.779     1117     992.2       53    SwPowerCap   |==================              |
    3335.577     1117     993.8       53    SwPowerCap   |==================              |
    3386.376     1117     993.8       53    SwPowerCap   |==================              |
    3437.028     1117     994.5       53    SwPowerCap   |==================              |
    3488.633     1117     994.5       53    SwPowerCap   |==================              |
    3539.508     1117     994.5       53    SwPowerCap   |==================              |
    3590.276     1117     994.5       53    SwPowerCap   |==================              |
    3640.855     1117     995.1       53    SwPowerCap   |==================              |
    3691.735     1117     995.1       53    SwPowerCap   |==================              |
    3742.888     1110     994.8       53    SwPowerCap   |==================              |
    3794.549     1110     994.8       53    SwPowerCap   |==================              |
    3845.471     1147     995.2       53    SwPowerCap   |===================             |
    3896.323     1147     995.2       53    SwPowerCap   |===================             |
    3947.429     1132     995.1       54    SwPowerCap   |==================              |
    3997.940     1132     995.1       54    SwPowerCap   |==================              |
    4049.092     1155     994.6       54    SwPowerCap   |===================             |
    4100.814     1155     994.6       54    SwPowerCap   |===================             |
    4151.660     1117     995.3       54    SwPowerCap   |==================              |
    4202.826     1117     995.3       54    SwPowerCap   |==================              |
Average Runtime: 1707.55 us
Average Throughput: 1287.82 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4126.762 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4041 J (avg 979.2 W over window)
SM Clock: avg 1239.6 MHz sd 122.8 MHz min 1170 MHz max 1965 MHz
Power: avg 892.8 W min 239.052 W max 1002.86 W
Temp: avg 49.7 C min 35 C max 52 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.693     1965     239.1       35          none   |================================|
      57.006     1965     239.1       35          none   |================================|
     107.225     1305     324.1       37          none   |=====================           |
     158.136     1305     324.1       37          none   |=====================           |
     208.627     1312     400.2       44    SwPowerCap   |=====================           |
     259.522     1312     400.2       44    SwPowerCap   |=====================           |
     310.649     1305     479.8       46    SwPowerCap   |=====================           |
     361.599     1305     479.8       46    SwPowerCap   |=====================           |
     411.730     1305     560.0       47    SwPowerCap   |=====================           |
     462.679     1305     560.0       47    SwPowerCap   |=====================           |
     513.821     1170     634.3       48    SwPowerCap   |===================             |
     564.716     1170     634.3       48    SwPowerCap   |===================             |
     614.972     1170     704.5       48    SwPowerCap   |===================             |
     665.982     1170     704.5       48    SwPowerCap   |===================             |
     716.119     1170     778.4       48    SwPowerCap   |===================             |
     767.061     1170     778.4       48    SwPowerCap   |===================             |
     817.182     1222     851.4       49    SwPowerCap   |====================            |
     868.197     1222     851.4       49    SwPowerCap   |====================            |
     919.216     1267     925.7       49    SwPowerCap   |=====================           |
     970.097     1267     925.7       49    SwPowerCap   |=====================           |
    1020.337     1237     998.7       49    SwPowerCap   |====================            |
    1071.092     1237     998.7       49    SwPowerCap   |====================            |
    1122.130     1252    1002.9       50    SwPowerCap   |====================            |
    1172.950     1252    1002.9       50    SwPowerCap   |====================            |
    1224.057     1177     996.7       50    SwPowerCap   |===================             |
    1274.912     1177     996.7       50    SwPowerCap   |===================             |
    1326.011     1245     991.3       50    SwPowerCap   |====================            |
    1376.811     1245     991.3       50    SwPowerCap   |====================            |
    1427.982     1170     987.7       51    SwPowerCap   |===================             |
    1478.787     1170     987.7       51    SwPowerCap   |===================             |
    1529.867     1177     985.5       50    SwPowerCap   |===================             |
    1580.684     1177     985.5       50    SwPowerCap   |===================             |
    1631.758     1252     990.8       50    SwPowerCap   |====================            |
    1682.521     1252     990.8       50    SwPowerCap   |====================            |
    1733.579     1170     991.1       51    SwPowerCap   |===================             |
    1784.397     1170     991.1       51    SwPowerCap   |===================             |
    1835.329     1230     992.5       51    SwPowerCap   |====================            |
    1886.234     1230     992.5       51    SwPowerCap   |====================            |
    1937.248     1177     994.5       51    SwPowerCap   |===================             |
    1988.085     1177     994.5       51    SwPowerCap   |===================             |
    2039.236     1260     994.5       51    SwPowerCap   |=====================           |
    2090.033     1260     994.5       51    SwPowerCap   |=====================           |
    2141.057     1237     993.8       51    SwPowerCap   |====================            |
    2191.842     1237     993.8       51    SwPowerCap   |====================            |
    2242.923     1237     994.2       51    SwPowerCap   |====================            |
    2293.772     1237     994.2       51    SwPowerCap   |====================            |
    2344.918     1230     993.9       51    SwPowerCap   |====================            |
    2395.737     1230     993.9       51    SwPowerCap   |====================            |
    2446.826     1170     992.4       52    SwPowerCap   |===================             |
    2497.651     1170     992.4       52    SwPowerCap   |===================             |
    2548.722     1207     992.4       51    SwPowerCap   |====================            |
    2599.541     1237     992.4       51    SwPowerCap   |====================            |
    2650.671     1237     992.4       51    SwPowerCap   |====================            |
    2701.420     1230     990.5       51    SwPowerCap   |====================            |
    2752.501     1230     990.5       51    SwPowerCap   |====================            |
    2803.319     1252     992.5       52    SwPowerCap   |====================            |
    2854.386     1252     992.5       52    SwPowerCap   |====================            |
    2905.159     1207     992.1       52    SwPowerCap   |====================            |
    2956.129     1207     992.1       52    SwPowerCap   |====================            |
    3007.036     1207     992.3       52    SwPowerCap   |====================            |
    3058.027     1207     992.3       52    SwPowerCap   |====================            |
    3108.864     1237     990.5       52    SwPowerCap   |====================            |
    3159.852     1237     990.5       52    SwPowerCap   |====================            |
    3210.708     1252     990.3       52    SwPowerCap   |====================            |
    3261.771     1252     990.3       52    SwPowerCap   |====================            |
    3312.616     1207     990.4       52    SwPowerCap   |====================            |
    3363.632     1207     990.4       52    SwPowerCap   |====================            |
    3414.433     1170     990.3       52    SwPowerCap   |===================             |
    3465.521     1170     990.3       52    SwPowerCap   |===================             |
    3516.353     1252     991.1       52    SwPowerCap   |====================            |
    3567.402     1252     991.1       52    SwPowerCap   |====================            |
    3618.259     1170     990.3       52    SwPowerCap   |===================             |
    3669.316     1170     990.3       52    SwPowerCap   |===================             |
    3720.097     1177     991.5       52    SwPowerCap   |===================             |
    3771.069     1177     991.5       52    SwPowerCap   |===================             |
    3821.895     1207     990.5       52    SwPowerCap   |====================            |
    3872.967     1207     990.5       52    SwPowerCap   |====================            |
    3923.745     1207     990.0       52    SwPowerCap   |====================            |
    3974.697     1207     990.0       52    SwPowerCap   |====================            |
    4024.834     1177     989.1       52    SwPowerCap   |===================             |
    4075.850     1177     989.1       52    SwPowerCap   |===================             |
Average Runtime: 1651.05 us
Average Throughput: 1331.89 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4234.587 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4153 J (avg 980.9 W over window)
SM Clock: avg 1253.8 MHz sd 141.5 MHz min 1102 MHz max 1965 MHz
Power: avg 893.1 W min 206.326 W max 1018.14 W
Temp: avg 50.0 C min 35 C max 52 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.313     1965     206.3       35          none   |================================|
      59.348     1965     244.1       43          none   |================================|
     110.275     1965     244.1       43          none   |================================|
     161.314     1342     338.1       45    SwPowerCap   |======================          |
     212.308     1342     338.1       45    SwPowerCap   |======================          |
     263.293     1237     420.9       46    SwPowerCap   |====================            |
     314.182     1237     420.9       46    SwPowerCap   |====================            |
     365.196     1290     504.9       46    SwPowerCap   |=====================           |
     416.092     1290     504.9       46    SwPowerCap   |=====================           |
     467.239     1267     590.6       49    SwPowerCap   |=====================           |
     518.190     1267     590.6       49    SwPowerCap   |=====================           |
     569.126     1102     663.6       49    SwPowerCap   |==================              |
     620.077     1102     663.6       49    SwPowerCap   |==================              |
     670.961     1222     736.3       49    SwPowerCap   |====================            |
     721.930     1222     736.3       49    SwPowerCap   |====================            |
     772.795     1185     825.6       49    SwPowerCap   |===================             |
     823.801     1185     825.6       49    SwPowerCap   |===================             |
     874.664     1200     883.7       50    SwPowerCap   |====================            |
     925.681     1200     883.7       50    SwPowerCap   |====================            |
     976.568     1222     971.8       50    SwPowerCap   |====================            |
    1027.165     1222     971.8       50    SwPowerCap   |====================            |
    1078.170     1215    1018.1       50    SwPowerCap   |====================            |
    1129.039     1215    1018.1       50    SwPowerCap   |====================            |
    1180.152     1230    1002.4       50    SwPowerCap   |====================            |
    1231.094     1230    1002.4       50    SwPowerCap   |====================            |
    1282.138     1245     998.9       50    SwPowerCap   |====================            |
    1333.075     1245     998.9       50    SwPowerCap   |====================            |
    1384.012     1215     994.6       50    SwPowerCap   |====================            |
    1434.913     1245     994.6       50    SwPowerCap   |====================            |
    1485.990     1245     993.3       51    SwPowerCap   |====================            |
    1537.034     1222     986.8       51    SwPowerCap   |====================            |
    1587.935     1222     986.8       51    SwPowerCap   |====================            |
    1639.033     1230     993.0       51    SwPowerCap   |====================            |
    1689.940     1230     993.0       51    SwPowerCap   |====================            |
    1740.910     1222     992.5       51    SwPowerCap   |====================            |
    1791.768     1222     992.5       51    SwPowerCap   |====================            |
    1842.781     1215     993.7       51    SwPowerCap   |====================            |
    1893.687     1215     993.7       51    SwPowerCap   |====================            |
    1944.651     1207     994.9       51    SwPowerCap   |====================            |
    1995.570     1207     994.9       51    SwPowerCap   |====================            |
    2045.878     1230     995.2       51    SwPowerCap   |====================            |
    2096.882     1230     995.2       51    SwPowerCap   |====================            |
    2147.815     1222     994.8       51    SwPowerCap   |====================            |
    2198.919     1222     994.8       51    SwPowerCap   |====================            |
    2249.817     1245     995.5       51    SwPowerCap   |====================            |
    2300.768     1245     995.5       51    SwPowerCap   |====================            |
    2351.723     1230     995.0       51    SwPowerCap   |====================            |
    2402.642     1230     995.0       51    SwPowerCap   |====================            |
    2453.743     1222     991.7       51    SwPowerCap   |====================            |
    2504.712     1222     991.7       51    SwPowerCap   |====================            |
    2555.782     1215     992.8       51    SwPowerCap   |====================            |
    2606.655     1215     992.8       51    SwPowerCap   |====================            |
    2657.697     1230     991.5       51    SwPowerCap   |====================            |
    2708.546     1230     991.5       51    SwPowerCap   |====================            |
    2759.517     1222     991.9       51    SwPowerCap   |====================            |
    2810.481     1222     991.9       51    SwPowerCap   |====================            |
    2861.401     1245     991.9       51    SwPowerCap   |====================            |
    2912.382     1245     991.9       51    SwPowerCap   |====================            |
    2963.260     1245     990.8       51    SwPowerCap   |====================            |
    3013.783     1245     990.8       51    SwPowerCap   |====================            |
    3064.762     1252     991.0       51    SwPowerCap   |====================            |
    3115.836     1252     991.0       51    SwPowerCap   |====================            |
    3166.850     1185     988.6       51    SwPowerCap   |===================             |
    3217.895     1185     988.6       51    SwPowerCap   |===================             |
    3268.957     1230     988.2       51    SwPowerCap   |====================            |
    3319.981     1230     988.2       51    SwPowerCap   |====================            |
    3370.994     1252     989.2       51    SwPowerCap   |====================            |
    3421.914     1252     989.2       51    SwPowerCap   |====================            |
    3471.954     1245     989.0       52    SwPowerCap   |====================            |
    3522.914     1245     989.0       52    SwPowerCap   |====================            |
    3572.952     1215     988.5       51    SwPowerCap   |====================            |
    3623.928     1215     988.5       51    SwPowerCap   |====================            |
    3673.983     1207     989.3       51    SwPowerCap   |====================            |
    3725.071     1207     989.3       51    SwPowerCap   |====================            |
    3776.098     1215     989.3       51    SwPowerCap   |====================            |
    3827.144     1215     989.3       51    SwPowerCap   |====================            |
    3878.088     1207     989.2       51    SwPowerCap   |====================            |
    3929.199     1207     989.2       51    SwPowerCap   |====================            |
    3980.160     1230     990.4       52    SwPowerCap   |====================            |
    4030.573     1230     990.4       52    SwPowerCap   |====================            |
    4081.642     1230     990.4       52    SwPowerCap   |====================            |
    4132.672     1230     990.4       52    SwPowerCap   |====================            |
    4183.751     1215     991.4       52    SwPowerCap   |====================            |
Average Runtime: 1687.21 us
Average Throughput: 1303.35 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4086.218 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4055 J (avg 992.4 W over window)
SM Clock: avg 1272.0 MHz sd 116.4 MHz min 1162 MHz max 1965 MHz
Power: avg 892.5 W min 234.465 W max 1010.05 W
Temp: avg 62.2 C min 47 C max 65 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.686     1965     234.5       47          none   |================================|
      77.725     1965     234.5       47          none   |================================|
     128.192     1320     317.4       53    SwPowerCap   |=====================           |
     179.082     1320     317.4       53    SwPowerCap   |=====================           |
     229.526     1290     396.1       57    SwPowerCap   |=====================           |
     280.486     1290     396.1       57    SwPowerCap   |=====================           |
     330.901     1282     479.6       59    SwPowerCap   |=====================           |
     381.794     1282     479.6       59    SwPowerCap   |=====================           |
     432.109     1282     563.6       60    SwPowerCap   |=====================           |
     482.988     1282     563.6       60    SwPowerCap   |=====================           |
     533.310     1290     647.2       61    SwPowerCap   |=====================           |
     584.189     1290     647.2       61    SwPowerCap   |=====================           |
     634.598     1252     723.7       61    SwPowerCap   |====================            |
     685.426     1252     723.7       61    SwPowerCap   |====================            |
     735.678     1185     793.5       61    SwPowerCap   |===================             |
     786.515     1185     793.5       61    SwPowerCap   |===================             |
     836.695     1230     863.7       61    SwPowerCap   |====================            |
     887.482     1230     863.7       61    SwPowerCap   |====================            |
     937.741     1237     933.4       61    SwPowerCap   |====================            |
     988.575     1237     933.4       61    SwPowerCap   |====================            |
    1039.196     1252    1005.3       62    SwPowerCap   |====================            |
    1090.124     1252    1005.3       62    SwPowerCap   |====================            |
    1140.462     1245    1010.1       62    SwPowerCap   |====================            |
    1191.347     1245    1010.1       62    SwPowerCap   |====================            |
    1241.809     1252    1004.2       62    SwPowerCap   |====================            |
    1292.735     1252    1004.2       62    SwPowerCap   |====================            |
    1342.987     1305    1000.5       63    SwPowerCap   |=====================           |
    1393.867     1230    1000.5       63    SwPowerCap   |====================            |
    1444.309     1230     995.8       63    SwPowerCap   |====================            |
    1495.210     1267     995.8       63    SwPowerCap   |=====================           |
    1545.443     1267     990.0       63    SwPowerCap   |=====================           |
    1596.275     1290     985.0       63    SwPowerCap   |=====================           |
    1646.397     1290     985.0       63    SwPowerCap   |=====================           |
    1697.157     1267     988.5       63    SwPowerCap   |=====================           |
    1747.269     1267     988.5       63    SwPowerCap   |=====================           |
    1798.036     1252     990.8       63    SwPowerCap   |====================            |
    1848.292     1252     990.8       63    SwPowerCap   |====================            |
    1899.036     1237     991.6       63    SwPowerCap   |====================            |
    1949.346     1237     991.6       63    SwPowerCap   |====================            |
    2000.224     1267     992.2       63    SwPowerCap   |=====================           |
    2050.648     1267     992.2       63    SwPowerCap   |=====================           |
    2101.580     1282     990.7       63    SwPowerCap   |=====================           |
    2151.957     1282     990.7       63    SwPowerCap   |=====================           |
    2202.911     1185     990.6       64    SwPowerCap   |===================             |
    2253.207     1185     990.6       64    SwPowerCap   |===================             |
    2304.093     1237     989.7       63    SwPowerCap   |====================            |
    2354.471     1237     989.7       63    SwPowerCap   |====================            |
    2405.366     1282     987.2       64    SwPowerCap   |=====================           |
    2455.665     1282     987.2       64    SwPowerCap   |=====================           |
    2506.546     1237     988.3       64    SwPowerCap   |====================            |
    2557.651     1237     988.3       64    SwPowerCap   |====================            |
    2608.562     1267     987.9       64    SwPowerCap   |=====================           |
    2659.679     1267     987.9       64    SwPowerCap   |=====================           |
    2710.562     1290     986.4       64    SwPowerCap   |=====================           |
    2762.607     1290     986.4       64    SwPowerCap   |=====================           |
    2813.676     1237     987.9       64    SwPowerCap   |====================            |
    2863.817     1237     987.9       64    SwPowerCap   |====================            |
    2914.739     1290     986.8       64    SwPowerCap   |=====================           |
    2965.847     1290     986.8       64    SwPowerCap   |=====================           |
    3016.309     1297     990.8       65    SwPowerCap   |=====================           |
    3067.418     1297     990.8       65    SwPowerCap   |=====================           |
    3118.476     1290     988.8       64    SwPowerCap   |=====================           |
    3169.437     1290     988.8       64    SwPowerCap   |=====================           |
    3219.591     1237     988.8       64    SwPowerCap   |====================            |
    3270.571     1237     988.8       64    SwPowerCap   |====================            |
    3321.653     1185     989.9       65    SwPowerCap   |===================             |
    3372.674     1185     989.9       65    SwPowerCap   |===================             |
    3423.738     1237     989.3       64    SwPowerCap   |====================            |
    3474.780     1237     989.3       64    SwPowerCap   |====================            |
    3525.808     1237     989.3       64    SwPowerCap   |====================            |
    3576.865     1237     989.3       64    SwPowerCap   |====================            |
    3627.826     1237     990.9       65    SwPowerCap   |====================            |
    3678.892     1237     990.9       65    SwPowerCap   |====================            |
    3729.821     1305     991.0       64    SwPowerCap   |=====================           |
    3780.865     1305     991.0       64    SwPowerCap   |=====================           |
    3831.856     1185     990.9       65    SwPowerCap   |===================             |
    3882.927     1185     990.9       65    SwPowerCap   |===================             |
    3933.931     1237     990.4       64    SwPowerCap   |====================            |
    3984.945     1237     990.4       64    SwPowerCap   |====================            |
    4035.103     1162     988.6       65    SwPowerCap   |===================             |
Average Runtime: 1628.54 us
Average Throughput: 1350.3 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4410.064 ms (87 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4348 J (avg 986.0 W over window)
SM Clock: avg 1130.2 MHz sd 138.4 MHz min 1035 MHz max 1965 MHz
Power: avg 899.3 W min 224.591 W max 1011.25 W
Temp: avg 55.7 C min 41 C max 58 C
Throttle: SwPowerCap

Trace (87 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.278     1965     224.6       41          none   |================================|
      58.763     1965     224.6       41          none   |================================|
     109.559     1432     286.2       48          none   |=======================         |
     160.538     1432     286.2       48          none   |=======================         |
     211.288     1080     370.9       50    SwPowerCap   |==================              |
     262.293     1080     370.9       50    SwPowerCap   |==================              |
     313.173     1147     483.9       52    SwPowerCap   |===================             |
     363.348     1147     483.9       52    SwPowerCap   |===================             |
     414.265     1140     567.6       54    SwPowerCap   |===================             |
     464.366     1140     567.6       54    SwPowerCap   |===================             |
     515.224     1147     646.4       55    SwPowerCap   |===================             |
     565.398     1147     646.4       55    SwPowerCap   |===================             |
     616.363     1035     722.5       55    SwPowerCap   |=================               |
     666.506     1035     722.5       55    SwPowerCap   |=================               |
     717.365     1087     796.2       55    SwPowerCap   |==================              |
     767.466     1087     796.2       55    SwPowerCap   |==================              |
     818.213     1095     867.3       55    SwPowerCap   |==================              |
     868.295     1095     867.3       55    SwPowerCap   |==================              |
     919.075     1095     938.9       56    SwPowerCap   |==================              |
     970.137     1095     938.9       56    SwPowerCap   |==================              |
    1020.410     1102    1011.2       56    SwPowerCap   |==================              |
    1070.540     1102    1011.2       56    SwPowerCap   |==================              |
    1121.287     1110     999.5       56    SwPowerCap   |==================              |
    1172.352     1110     999.5       56    SwPowerCap   |==================              |
    1223.189     1102     999.8       56    SwPowerCap   |==================              |
    1273.457     1102     999.8       56    SwPowerCap   |==================              |
    1324.198     1095     995.9       56    SwPowerCap   |==================              |
    1374.406     1095     995.9       56    SwPowerCap   |==================              |
    1425.255     1102     989.4       56    SwPowerCap   |==================              |
    1475.615     1102     989.4       56    SwPowerCap   |==================              |
    1526.445     1102     985.3       56    SwPowerCap   |==================              |
    1576.691     1102     985.3       56    SwPowerCap   |==================              |
    1627.625     1110     986.9       56    SwPowerCap   |==================              |
    1677.786     1110     986.9       56    SwPowerCap   |==================              |
    1728.729     1102     989.0       56    SwPowerCap   |==================              |
    1778.935     1102     989.0       56    SwPowerCap   |==================              |
    1829.833     1095     989.9       57    SwPowerCap   |==================              |
    1880.326     1095     989.9       57    SwPowerCap   |==================              |
    1931.270     1102     990.6       56    SwPowerCap   |==================              |
    1981.607     1102     990.6       56    SwPowerCap   |==================              |
    2032.083     1125     989.9       57    SwPowerCap   |==================              |
    2082.359     1125     989.9       57    SwPowerCap   |==================              |
    2133.215     1117     989.9       57    SwPowerCap   |==================              |
    2183.354     1117     989.8       57    SwPowerCap   |==================              |
    2234.075     1110     989.7       57    SwPowerCap   |==================              |
    2285.173     1110     989.7       57    SwPowerCap   |==================              |
    2335.981     1087     990.2       57    SwPowerCap   |==================              |
    2386.951     1087     990.2       57    SwPowerCap   |==================              |
    2437.699     1110     990.8       57    SwPowerCap   |==================              |
    2487.899     1110     990.8       57    SwPowerCap   |==================              |
    2538.723     1095     993.4       57    SwPowerCap   |==================              |
    2588.988     1095     993.4       57    SwPowerCap   |==================              |
    2639.843     1102     993.4       57    SwPowerCap   |==================              |
    2690.185     1102     993.4       57    SwPowerCap   |==================              |
    2741.056     1102     993.6       57    SwPowerCap   |==================              |
    2791.285     1102     993.6       57    SwPowerCap   |==================              |
    2842.101     1072     994.5       57    SwPowerCap   |=================               |
    2892.193     1072     994.5       57    SwPowerCap   |=================               |
    2943.051     1095     994.3       57    SwPowerCap   |==================              |
    2993.214     1095     994.3       57    SwPowerCap   |==================              |
    3044.271     1095     993.8       57    SwPowerCap   |==================              |
    3095.461     1095     993.8       57    SwPowerCap   |==================              |
    3146.259     1110     992.8       57    SwPowerCap   |==================              |
    3196.480     1110     992.8       57    SwPowerCap   |==================              |
    3247.194     1095     992.5       57    SwPowerCap   |==================              |
    3297.528     1095     992.5       57    SwPowerCap   |==================              |
    3348.228     1102     991.3       57    SwPowerCap   |==================              |
    3398.502     1102     991.3       57    SwPowerCap   |==================              |
    3449.291     1102     990.6       57    SwPowerCap   |==================              |
    3499.504     1102     990.6       57    SwPowerCap   |==================              |
    3550.299     1087     989.1       57    SwPowerCap   |==================              |
    3600.524     1087     989.1       57    SwPowerCap   |==================              |
    3651.392     1110     988.5       57    SwPowerCap   |==================              |
    3701.643     1110     988.5       57    SwPowerCap   |==================              |
    3752.427     1102     988.3       57    SwPowerCap   |==================              |
    3802.636     1102     988.3       57    SwPowerCap   |==================              |
    3853.604     1102     987.2       57    SwPowerCap   |==================              |
    3903.966     1102     987.2       57    SwPowerCap   |==================              |
    3954.758     1110     987.4       58    SwPowerCap   |==================              |
    4005.008     1110     987.4       58    SwPowerCap   |==================              |
    4055.839     1102     987.7       57    SwPowerCap   |==================              |
    4106.036     1102     987.7       57    SwPowerCap   |==================              |
    4156.809     1102     987.7       58    SwPowerCap   |==================              |
    4207.066     1102     987.7       58    SwPowerCap   |==================              |
    4257.773     1125     986.6       58    SwPowerCap   |==================              |
    4308.932     1125     986.6       58    SwPowerCap   |==================              |
    4359.645     1117     989.0       58    SwPowerCap   |==================              |
Average Runtime: 1754.93 us
Average Throughput: 1253.05 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4219.039 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4151 J (avg 984.0 W over window)
SM Clock: avg 1167.1 MHz sd 181.4 MHz min 1095 MHz max 1965 MHz
Power: avg 889.5 W min 205.988 W max 1001.15 W
Temp: avg 50.7 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.634     1965     206.0       35          none   |================================|
      52.165     1965     206.0       35          none   |================================|
     102.473     1965     286.2       41          none   |================================|
     153.527     1965     286.2       41          none   |================================|
     204.695     1132     349.6       44    SwPowerCap   |==================              |
     255.794     1132     349.6       44    SwPowerCap   |==================              |
     305.922     1155     433.7       46    SwPowerCap   |===================             |
     356.023     1155     433.7       46    SwPowerCap   |===================             |
     407.092     1207     533.5       47    SwPowerCap   |====================            |
     457.209     1207     533.5       47    SwPowerCap   |====================            |
     508.351     1147     595.8       48    SwPowerCap   |===================             |
     559.437     1147     595.8       48    SwPowerCap   |===================             |
     610.586     1230     685.0       50    SwPowerCap   |====================            |
     661.564     1230     685.0       50    SwPowerCap   |====================            |
     712.618     1140     768.5       49    SwPowerCap   |===================             |
     763.560     1140     768.5       49    SwPowerCap   |===================             |
     814.544     1125     844.7       50    SwPowerCap   |==================              |
     865.622     1125     844.7       50    SwPowerCap   |==================              |
     916.582     1140     921.1       50    SwPowerCap   |===================             |
     967.655     1140     921.1       50    SwPowerCap   |===================             |
    1018.505     1155     995.7       50    SwPowerCap   |===================             |
    1069.544     1155     995.7       50    SwPowerCap   |===================             |
    1120.611     1102    1001.1       50    SwPowerCap   |==================              |
    1171.662     1102    1001.1       50    SwPowerCap   |==================              |
    1222.690     1117     999.3       51    SwPowerCap   |==================              |
    1273.680     1117     999.3       51    SwPowerCap   |==================              |
    1324.772     1095     995.4       51    SwPowerCap   |==================              |
    1375.665     1095     995.4       51    SwPowerCap   |==================              |
    1426.675     1117     994.6       51    SwPowerCap   |==================              |
    1477.598     1117     994.6       51    SwPowerCap   |==================              |
    1528.575     1125     993.7       51    SwPowerCap   |==================              |
    1579.519     1102     993.7       51    SwPowerCap   |==================              |
    1630.495     1102     991.2       51    SwPowerCap   |==================              |
    1681.427     1117     995.7       51    SwPowerCap   |==================              |
    1732.404     1117     995.7       51    SwPowerCap   |==================              |
    1783.486     1117     993.7       52    SwPowerCap   |==================              |
    1834.478     1117     993.7       52    SwPowerCap   |==================              |
    1885.548     1117     994.1       52    SwPowerCap   |==================              |
    1936.579     1117     994.1       52    SwPowerCap   |==================              |
    1987.579     1140     995.9       52    SwPowerCap   |===================             |
    2038.363     1140     995.9       52    SwPowerCap   |===================             |
    2089.386     1110     995.1       52    SwPowerCap   |==================              |
    2140.484     1110     995.1       52    SwPowerCap   |==================              |
    2191.471     1140     994.3       52    SwPowerCap   |===================             |
    2242.483     1140     994.3       52    SwPowerCap   |===================             |
    2293.423     1110     992.6       52    SwPowerCap   |==================              |
    2344.331     1110     992.6       52    SwPowerCap   |==================              |
    2395.244     1110     992.8       52    SwPowerCap   |==================              |
    2446.077     1110     992.8       52    SwPowerCap   |==================              |
    2497.127     1132     993.2       52    SwPowerCap   |==================              |
    2548.909     1132     993.2       52    SwPowerCap   |==================              |
    2599.016     1110     991.4       52    SwPowerCap   |==================              |
    2649.847     1110     991.4       52    SwPowerCap   |==================              |
    2700.070     1095     991.3       53    SwPowerCap   |==================              |
    2750.851     1095     991.3       53    SwPowerCap   |==================              |
    2800.982     1102     991.1       52    SwPowerCap   |==================              |
    2851.833     1102     991.1       52    SwPowerCap   |==================              |
    2902.009     1110     990.1       53    SwPowerCap   |==================              |
    2952.916     1110     990.1       53    SwPowerCap   |==================              |
    3004.046     1117     990.0       53    SwPowerCap   |==================              |
    3054.942     1117     990.0       53    SwPowerCap   |==================              |
    3105.305     1125     989.7       53    SwPowerCap   |==================              |
    3156.189     1125     989.7       53    SwPowerCap   |==================              |
    3206.504     1117     990.1       53    SwPowerCap   |==================              |
    3257.414     1117     990.1       53    SwPowerCap   |==================              |
    3307.512     1102     991.4       53    SwPowerCap   |==================              |
    3358.417     1102     991.4       53    SwPowerCap   |==================              |
    3408.719     1147     991.2       53    SwPowerCap   |===================             |
    3459.599     1147     991.2       53    SwPowerCap   |===================             |
    3509.965     1110     991.1       53    SwPowerCap   |==================              |
    3560.844     1110     991.1       53    SwPowerCap   |==================              |
    3611.025     1110     991.8       53    SwPowerCap   |==================              |
    3661.832     1110     991.8       53    SwPowerCap   |==================              |
    3712.101     1125     991.3       53    SwPowerCap   |==================              |
    3762.942     1125     991.3       53    SwPowerCap   |==================              |
    3813.107     1132     993.6       53    SwPowerCap   |==================              |
    3863.919     1132     993.6       53    SwPowerCap   |==================              |
    3914.084     1110     993.8       53    SwPowerCap   |==================              |
    3964.933     1110     993.8       53    SwPowerCap   |==================              |
    4015.203     1132     994.8       54    SwPowerCap   |==================              |
    4066.131     1132     994.8       54    SwPowerCap   |==================              |
    4116.613     1140     994.4       54    SwPowerCap   |===================             |
    4167.521     1140     994.4       54    SwPowerCap   |===================             |
Average Runtime: 1678.86 us
Average Throughput: 1309.83 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4361.592 ms (86 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4323 J (avg 991.2 W over window)
SM Clock: avg 1131.5 MHz sd 138.6 MHz min 1057 MHz max 1965 MHz
Power: avg 891.2 W min 215.537 W max 1011.89 W
Temp: avg 50.3 C min 35 C max 53 C
Throttle: SwPowerCap

Trace (86 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.729     1965     215.5       35          none   |================================|
      52.170     1965     215.5       35          none   |================================|
     102.343     1425     259.6       35          none   |=======================         |
     153.503     1425     259.6       35          none   |=======================         |
     204.613     1147     364.6       45    SwPowerCap   |===================             |
     254.879     1147     364.6       45    SwPowerCap   |===================             |
     305.004     1170     448.2       46    SwPowerCap   |===================             |
     355.246     1170     448.2       46    SwPowerCap   |===================             |
     405.607     1132     515.4       47    SwPowerCap   |==================              |
     456.740     1132     515.4       47    SwPowerCap   |==================              |
     507.056     1117     601.0       48    SwPowerCap   |==================              |
     557.189     1117     601.0       48    SwPowerCap   |==================              |
     607.517     1057     682.7       49    SwPowerCap   |=================               |
     657.942     1057     682.7       49    SwPowerCap   |=================               |
     708.354     1102     768.0       49    SwPowerCap   |==================              |
     759.282     1102     768.0       49    SwPowerCap   |==================              |
     810.407     1095     840.7       49    SwPowerCap   |==================              |
     861.106     1095     840.7       49    SwPowerCap   |==================              |
     911.390     1102     914.7       49    SwPowerCap   |==================              |
     962.418     1102     914.7       49    SwPowerCap   |==================              |
    1013.206     1125     975.5       50    SwPowerCap   |==================              |
    1063.555     1125     975.5       50    SwPowerCap   |==================              |
    1114.040     1110    1011.9       50    SwPowerCap   |==================              |
    1164.475     1110    1011.9       50    SwPowerCap   |==================              |
    1214.669     1102    1001.6       50    SwPowerCap   |==================              |
    1265.836     1102    1001.6       50    SwPowerCap   |==================              |
    1316.004     1095     999.6       50    SwPowerCap   |==================              |
    1367.143     1095     999.6       50    SwPowerCap   |==================              |
    1417.330     1095     994.6       51    SwPowerCap   |==================              |
    1468.131     1110     994.6       51    SwPowerCap   |==================              |
    1518.263     1110     990.6       51    SwPowerCap   |==================              |
    1568.979     1110     990.6       51    SwPowerCap   |==================              |
    1619.362     1110     991.0       51    SwPowerCap   |==================              |
    1670.538     1095     991.7       51    SwPowerCap   |==================              |
    1721.804     1095     991.7       51    SwPowerCap   |==================              |
    1771.972     1110     992.4       51    SwPowerCap   |==================              |
    1822.408     1110     992.4       51    SwPowerCap   |==================              |
    1873.516     1087     991.6       51    SwPowerCap   |==================              |
    1923.976     1087     991.6       51    SwPowerCap   |==================              |
    1975.156     1102     990.5       51    SwPowerCap   |==================              |
    2025.337     1102     990.5       51    SwPowerCap   |==================              |
    2075.845     1087     989.2       52    SwPowerCap   |==================              |
    2126.132     1087     989.2       52    SwPowerCap   |==================              |
    2177.731     1110     989.3       51    SwPowerCap   |==================              |
    2228.445     1110     989.3       51    SwPowerCap   |==================              |
    2279.236     1110     988.6       52    SwPowerCap   |==================              |
    2329.622     1110     988.6       52    SwPowerCap   |==================              |
    2380.412     1110     988.6       52    SwPowerCap   |==================              |
    2431.411     1110     988.6       52    SwPowerCap   |==================              |
    2482.651     1095     988.8       52    SwPowerCap   |==================              |
    2533.124     1095     988.8       52    SwPowerCap   |==================              |
    2583.505     1102     989.6       52    SwPowerCap   |==================              |
    2634.521     1102     989.6       52    SwPowerCap   |==================              |
    2685.810     1087     988.5       52    SwPowerCap   |==================              |
    2736.011     1087     988.5       52    SwPowerCap   |==================              |
    2786.425     1102     989.8       52    SwPowerCap   |==================              |
    2838.242     1102     989.8       52    SwPowerCap   |==================              |
    2889.259     1095     990.8       52    SwPowerCap   |==================              |
    2940.185     1095     990.8       52    SwPowerCap   |==================              |
    2991.348     1110     991.3       52    SwPowerCap   |==================              |
    3041.720     1110     991.3       52    SwPowerCap   |==================              |
    3092.265     1110     991.1       52    SwPowerCap   |==================              |
    3143.370     1110     991.1       52    SwPowerCap   |==================              |
    3193.722     1102     991.1       52    SwPowerCap   |==================              |
    3244.781     1102     991.1       52    SwPowerCap   |==================              |
    3295.978     1110     990.8       52    SwPowerCap   |==================              |
    3347.810     1110     990.8       52    SwPowerCap   |==================              |
    3398.152     1110     990.4       52    SwPowerCap   |==================              |
    3449.020     1110     990.4       52    SwPowerCap   |==================              |
    3499.494     1095     990.3       53    SwPowerCap   |==================              |
    3550.402     1095     990.3       53    SwPowerCap   |==================              |
    3600.748     1057     990.6       53    SwPowerCap   |=================               |
    3651.000     1057     990.6       53    SwPowerCap   |=================               |
    3702.776     1102     990.1       53    SwPowerCap   |==================              |
    3753.800     1102     990.1       53    SwPowerCap   |==================              |
    3804.491     1110     989.3       53    SwPowerCap   |==================              |
    3854.743     1110     989.3       53    SwPowerCap   |==================              |
    3905.221     1117     989.8       53    SwPowerCap   |==================              |
    3956.083     1117     989.8       53    SwPowerCap   |==================              |
    4006.784     1087     990.7       53    SwPowerCap   |==================              |
    4057.679     1087     990.7       53    SwPowerCap   |==================              |
    4107.952     1095     990.4       53    SwPowerCap   |==================              |
    4158.776     1095     990.4       53    SwPowerCap   |==================              |
    4209.166     1095     990.4       53    SwPowerCap   |==================              |
    4260.109     1095     990.4       53    SwPowerCap   |==================              |
    4310.522     1102     991.0       53    SwPowerCap   |==================              |
Average Runtime: 1738.17 us
Average Throughput: 1265.14 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4070.095 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3968 J (avg 975.2 W over window)
SM Clock: avg 1256.0 MHz sd 146.9 MHz min 1087 MHz max 1965 MHz
Power: avg 885.8 W min 215.101 W max 1012.56 W
Temp: avg 55.5 C min 40 C max 58 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.632     1965     215.1       40          none   |================================|
      61.460     1965     240.6       40          none   |================================|
     112.255     1965     240.6       40          none   |================================|
     162.570     1305     334.4       49    SwPowerCap   |=====================           |
     213.368     1305     334.4       49    SwPowerCap   |=====================           |
     263.608     1170     415.1       51    SwPowerCap   |===================             |
     314.490     1170     415.1       51    SwPowerCap   |===================             |
     364.601     1237     482.8       52    SwPowerCap   |====================            |
     415.472     1237     482.8       52    SwPowerCap   |====================            |
     465.608     1237     584.1       53    SwPowerCap   |====================            |
     516.491     1237     584.1       53    SwPowerCap   |====================            |
     566.768     1087     653.3       54    SwPowerCap   |==================              |
     617.698     1087     653.3       54    SwPowerCap   |==================              |
     668.097     1147     728.1       54    SwPowerCap   |===================             |
     718.987     1147     728.1       54    SwPowerCap   |===================             |
     769.366     1125     811.3       54    SwPowerCap   |==================              |
     820.227     1125     811.3       54    SwPowerCap   |==================              |
     870.594     1147     884.2       55    SwPowerCap   |===================             |
     921.395     1147     884.2       55    SwPowerCap   |===================             |
     971.511     1230     956.9       55    SwPowerCap   |====================            |
    1022.524     1230     956.9       55    SwPowerCap   |====================            |
    1073.609     1237    1012.6       56    SwPowerCap   |====================            |
    1124.371     1237    1012.6       56    SwPowerCap   |====================            |
    1174.501     1282     999.8       56    SwPowerCap   |=====================           |
    1225.248     1222     999.8       56    SwPowerCap   |====================            |
    1276.395     1222     998.1       56    SwPowerCap   |====================            |
    1327.169     1237     993.6       56    SwPowerCap   |====================            |
    1377.471     1237     993.6       56    SwPowerCap   |====================            |
    1428.305     1267     987.9       56    SwPowerCap   |=====================           |
    1478.589     1267     987.9       56    SwPowerCap   |=====================           |
    1529.426     1162     985.1       56    SwPowerCap   |===================             |
    1579.912     1162     985.1       56    SwPowerCap   |===================             |
    1630.819     1237     989.0       56    SwPowerCap   |====================            |
    1681.171     1237     989.0       56    SwPowerCap   |====================            |
    1732.024     1237     990.7       56    SwPowerCap   |====================            |
    1782.263     1237     990.7       56    SwPowerCap   |====================            |
    1833.148     1260     991.4       57    SwPowerCap   |=====================           |
    1883.267     1260     991.4       57    SwPowerCap   |=====================           |
    1934.127     1237     992.3       57    SwPowerCap   |====================            |
    1984.413     1237     992.3       57    SwPowerCap   |====================            |
    2035.379     1237     992.1       57    SwPowerCap   |====================            |
    2085.705     1237     992.1       57    SwPowerCap   |====================            |
    2136.540     1162     987.6       57    SwPowerCap   |===================             |
    2186.822     1162     987.6       57    SwPowerCap   |===================             |
    2237.628     1282     989.0       57    SwPowerCap   |=====================           |
    2288.818     1282     989.0       57    SwPowerCap   |=====================           |
    2339.716     1237     988.2       57    SwPowerCap   |====================            |
    2389.895     1237     988.2       57    SwPowerCap   |====================            |
    2440.796     1260     988.4       57    SwPowerCap   |=====================           |
    2491.800     1260     988.4       57    SwPowerCap   |=====================           |
    2542.769     1260     991.4       57    SwPowerCap   |=====================           |
    2593.822     1260     991.4       57    SwPowerCap   |=====================           |
    2644.838     1237     989.0       57    SwPowerCap   |====================            |
    2695.830     1237     989.0       57    SwPowerCap   |====================            |
    2746.861     1267     989.6       57    SwPowerCap   |=====================           |
    2797.813     1267     989.6       57    SwPowerCap   |=====================           |
    2848.951     1237     988.7       57    SwPowerCap   |====================            |
    2900.045     1237     988.7       57    SwPowerCap   |====================            |
    2951.182     1230     988.6       58    SwPowerCap   |====================            |
    3002.270     1230     988.6       58    SwPowerCap   |====================            |
    3053.337     1260     988.3       58    SwPowerCap   |=====================           |
    3104.326     1260     988.3       58    SwPowerCap   |=====================           |
    3155.362     1237     989.8       58    SwPowerCap   |====================            |
    3206.346     1237     989.8       58    SwPowerCap   |====================            |
    3257.414     1260     990.3       58    SwPowerCap   |=====================           |
    3308.284     1260     990.3       58    SwPowerCap   |=====================           |
    3359.311     1260     989.8       58    SwPowerCap   |=====================           |
    3411.107     1260     989.8       58    SwPowerCap   |=====================           |
    3462.292     1237     990.0       58    SwPowerCap   |====================            |
    3513.081     1237     990.0       58    SwPowerCap   |====================            |
    3563.346     1237     990.5       58    SwPowerCap   |====================            |
    3614.222     1237     990.5       58    SwPowerCap   |====================            |
    3664.445     1200     990.3       58    SwPowerCap   |====================            |
    3715.247     1200     990.3       58    SwPowerCap   |====================            |
    3765.611     1245     990.1       58    SwPowerCap   |====================            |
    3816.530     1245     990.1       58    SwPowerCap   |====================            |
    3866.825     1260     991.1       58    SwPowerCap   |=====================           |
    3917.795     1260     991.1       58    SwPowerCap   |=====================           |
    3968.110     1267     990.4       58    SwPowerCap   |=====================           |
    4019.274     1267     990.4       58    SwPowerCap   |=====================           |
Average Runtime: 1620.95 us
Average Throughput: 1356.62 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4129.959 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4125 J (avg 999.0 W over window)
SM Clock: avg 1199.2 MHz sd 157.1 MHz min 1102 MHz max 1965 MHz
Power: avg 892.1 W min 208.298 W max 1009.82 W
Temp: avg 50.1 C min 35 C max 53 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.750     1965     208.3       35          none   |================================|
      54.233     1965     249.4       35          none   |================================|
     105.241     1965     249.4       35          none   |================================|
     156.782     1207     336.6       43          none   |====================            |
     207.813     1207     336.6       43          none   |====================            |
     258.937     1260     422.3       46    SwPowerCap   |=====================           |
     309.927     1260     422.3       46    SwPowerCap   |=====================           |
     360.143     1275     507.4       47    SwPowerCap   |=====================           |
     411.139     1275     507.4       47    SwPowerCap   |=====================           |
     464.196     1237     589.5       48    SwPowerCap   |====================            |
     514.437     1237     589.5       48    SwPowerCap   |====================            |
     564.545     1125     658.3       48    SwPowerCap   |==================              |
     615.546     1125     658.3       48    SwPowerCap   |==================              |
     666.629     1110     746.9       48    SwPowerCap   |==================              |
     717.785     1110     746.9       48    SwPowerCap   |==================              |
     768.889     1140     821.2       49    SwPowerCap   |===================             |
     820.022     1140     821.2       49    SwPowerCap   |===================             |
     871.178     1185     895.5       49    SwPowerCap   |===================             |
     922.157     1185     895.5       49    SwPowerCap   |===================             |
     973.257     1170     968.5       49    SwPowerCap   |===================             |
    1024.151     1170     968.5       49    SwPowerCap   |===================             |
    1075.115     1170    1009.8       50    SwPowerCap   |===================             |
    1126.297     1170    1009.8       50    SwPowerCap   |===================             |
    1177.251     1207    1001.7       50    SwPowerCap   |====================            |
    1228.388     1207    1001.7       50    SwPowerCap   |====================            |
    1279.440     1147     996.0       50    SwPowerCap   |===================             |
    1330.616     1147     996.0       50    SwPowerCap   |===================             |
    1381.680     1170     990.6       51    SwPowerCap   |===================             |
    1431.966     1170     990.6       51    SwPowerCap   |===================             |
    1483.160     1125     987.2       50    SwPowerCap   |==================              |
    1533.619     1125     987.2       50    SwPowerCap   |==================              |
    1584.809     1170     986.0       51    SwPowerCap   |===================             |
    1634.959     1170     986.0       51    SwPowerCap   |===================             |
    1685.135     1170     986.3       51    SwPowerCap   |===================             |
    1736.253     1170     986.3       51    SwPowerCap   |===================             |
    1787.580     1237     988.4       51    SwPowerCap   |====================            |
    1838.225     1237     988.4       51    SwPowerCap   |====================            |
    1888.630     1207     989.6       51    SwPowerCap   |====================            |
    1939.593     1207     989.6       51    SwPowerCap   |====================            |
    1990.877     1117     992.2       51    SwPowerCap   |==================              |
    2041.106     1117     992.2       51    SwPowerCap   |==================              |
    2092.175     1117     993.0       51    SwPowerCap   |==================              |
    2143.305     1117     993.0       51    SwPowerCap   |==================              |
    2194.374     1102     992.7       52    SwPowerCap   |==================              |
    2245.421     1170     991.7       52    SwPowerCap   |===================             |
    2295.573     1170     991.7       51    SwPowerCap   |===================             |
    2346.463     1207     993.3       52    SwPowerCap   |====================            |
    2397.516     1207     993.3       52    SwPowerCap   |====================            |
    2448.654     1185     992.6       52    SwPowerCap   |===================             |
    2499.782     1185     992.6       52    SwPowerCap   |===================             |
    2551.140     1215     997.7       52    SwPowerCap   |====================            |
    2601.966     1215     997.7       52    SwPowerCap   |====================            |
    2653.044     1185     998.3       52    SwPowerCap   |===================             |
    2703.911     1185     998.3       52    SwPowerCap   |===================             |
    2754.145     1237     997.9       52    SwPowerCap   |====================            |
    2805.065     1237     997.9       52    SwPowerCap   |====================            |
    2855.270     1110     996.6       52    SwPowerCap   |==================              |
    2905.655     1110     996.6       52    SwPowerCap   |==================              |
    2956.025     1237     992.8       52    SwPowerCap   |====================            |
    3006.949     1237     992.8       52    SwPowerCap   |====================            |
    3057.768     1110     997.0       53    SwPowerCap   |==================              |
    3108.410     1110     997.0       53    SwPowerCap   |==================              |
    3159.692     1125     996.6       52    SwPowerCap   |==================              |
    3210.875     1125     996.6       52    SwPowerCap   |==================              |
    3261.371     1140     997.5       52    SwPowerCap   |===================             |
    3312.543     1140     997.5       52    SwPowerCap   |===================             |
    3363.162     1110     995.1       52    SwPowerCap   |==================              |
    3414.366     1110     995.1       52    SwPowerCap   |==================              |
    3465.158     1170     995.3       52    SwPowerCap   |===================             |
    3516.005     1170     995.3       52    SwPowerCap   |===================             |
    3567.563     1110     992.6       53    SwPowerCap   |==================              |
    3617.817     1110     992.6       53    SwPowerCap   |==================              |
    3669.583     1125     994.1       53    SwPowerCap   |==================              |
    3720.746     1125     994.1       53    SwPowerCap   |==================              |
    3771.334     1215     995.3       53    SwPowerCap   |====================            |
    3822.661     1215     995.3       53    SwPowerCap   |====================            |
    3874.381     1140     996.2       53    SwPowerCap   |===================             |
    3925.379     1140     996.2       53    SwPowerCap   |===================             |
    3975.976     1170     996.1       53    SwPowerCap   |===================             |
    4026.221     1170     996.1       53    SwPowerCap   |===================             |
    4076.766     1125     992.0       53    SwPowerCap   |==================              |
Average Runtime: 1647.99 us
Average Throughput: 1334.37 TFLOP/s
```

</details>
