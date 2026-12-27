# cuBLASLt bf16 GEMM Sample

## Square Shapes

### 2048x2048x2048

<details>
<summary>10 runs</summary>

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 314.395 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 295 J (avg 938.5 W over window)
SM Clock: avg 1793.5 MHz sd 171.6 MHz min 1612 MHz max 1965 MHz
Power: avg 314.5 W min 245.237 W max 408.95 W
Temp: avg 38.2 C min 33 C max 44 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.417     1965     245.3       33          none   |================================|
      51.589     1965     245.2       33          none   |================================|
     101.864     1965     245.2       33          none   |================================|
     152.259     1612     333.2       42    SwPowerCap   |==========================      |
     212.565     1627     408.9       44    SwPowerCap   |==========================      |
     263.446     1627     408.9       44    SwPowerCap   |==========================      |
Average Runtime: 15.5631 us
Average Throughput: 1103.88 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 305.985 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 267 J (avg 872.6 W over window)
SM Clock: avg 1737.3 MHz sd 161.3 MHz min 1612 MHz max 1965 MHz
Power: avg 318.5 W min 237.697 W max 399.225 W
Temp: avg 48.7 C min 43 C max 53 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.262     1965     237.7       43          none   |================================|
      52.231     1965     237.7       43          none   |================================|
     102.965     1635     318.6       50          none   |===========================     |
     153.768     1635     318.6       50          none   |===========================     |
     204.567     1612     399.2       53    SwPowerCap   |==========================      |
     255.384     1612     399.2       53    SwPowerCap   |==========================      |
Average Runtime: 15.5969 us
Average Throughput: 1101.49 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 306.891 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 300 J (avg 978.0 W over window)
SM Clock: avg 1760.0 MHz sd 145.1 MHz min 1650 MHz max 1965 MHz
Power: avg 298.1 W min 215.801 W max 378.728 W
Temp: avg 43.0 C min 37 C max 47 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.181     1965     215.8       37          none   |================================|
      52.101     1965     215.8       37          none   |================================|
     102.926     1665     299.7       45    SwPowerCap   |===========================     |
     154.053     1665     299.7       45    SwPowerCap   |===========================     |
     204.874     1650     378.7       47    SwPowerCap   |===========================     |
     255.982     1650     378.7       47    SwPowerCap   |===========================     |
Average Runtime: 15.5802 us
Average Throughput: 1102.68 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 357.547 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 354 J (avg 992.6 W over window)
SM Clock: avg 1718.3 MHz sd 156.1 MHz min 1612 MHz max 1965 MHz
Power: avg 358.0 W min 252.118 W max 493.839 W
Temp: avg 46.1 C min 40 C max 51 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.279     1965     252.1       40          none   |================================|
      52.357     1965     252.1       40          none   |================================|
     103.094     1627     338.3       47          none   |==========================      |
     154.156     1627     338.3       47          none   |==========================      |
     204.972     1612     415.6       49    SwPowerCap   |==========================      |
     255.889     1612     415.6       49    SwPowerCap   |==========================      |
     306.764     1620     493.8       51    SwPowerCap   |==========================      |
Average Runtime: 15.6324 us
Average Throughput: 1098.99 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 306.148 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 342 J (avg 1118.5 W over window)
SM Clock: avg 1855.0 MHz sd 155.6 MHz min 1635 MHz max 1965 MHz
Power: avg 285.7 W min 221.9 W max 359.881 W
Temp: avg 39.0 C min 36 C max 45 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.248     1965     221.9       36          none   |================================|
      51.776     1965     221.9       36          none   |================================|
     102.765     1965     275.4       36          none   |================================|
     153.496     1965     275.4       36          none   |================================|
     204.361     1635     359.9       45    SwPowerCap   |===========================     |
     255.083     1635     359.9       45    SwPowerCap   |===========================     |
Average Runtime: 15.439 us
Average Throughput: 1112.76 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 307.211 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 254 J (avg 827.5 W over window)
SM Clock: avg 1803.7 MHz sd 161.5 MHz min 1635 MHz max 1965 MHz
Power: avg 303.2 W min 245.223 W max 413.952 W
Temp: avg 34.5 C min 31 C max 40 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.332     1965     245.2       31          none   |================================|
      52.672     1965     245.3       31          none   |================================|
     103.620     1965     245.3       31          none   |================================|
     154.470     1635     334.8       37          none   |===========================     |
     205.358     1635     334.8       37          none   |===========================     |
     256.210     1657     414.0       40    SwPowerCap   |===========================     |
Average Runtime: 15.3837 us
Average Throughput: 1116.76 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 308.453 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 300 J (avg 973.0 W over window)
SM Clock: avg 1785.0 MHz sd 136.4 MHz min 1635 MHz max 1965 MHz
Power: avg 293.5 W min 232.633 W max 366.205 W
Temp: avg 32.0 C min 29 C max 38 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.315     1965     232.6       29          none   |================================|
      53.736     1965     232.6       29          none   |================================|
     104.607     1755     281.6       29          none   |=============================   |
     155.552     1755     281.6       29          none   |=============================   |
     206.468     1635     366.2       38    SwPowerCap   |===========================     |
     257.415     1635     366.2       38    SwPowerCap   |===========================     |
Average Runtime: 15.4505 us
Average Throughput: 1111.93 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 356.011 ms (7 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 345 J (avg 971.3 W over window)
SM Clock: avg 1782.7 MHz sd 158.1 MHz min 1635 MHz max 1965 MHz
Power: avg 317.0 W min 220.031 W max 417.722 W
Temp: avg 32.4 C min 27 C max 37 C
Throttle: SwPowerCap

Trace (7 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.200     1965     220.0       27          none   |================================|
      51.368     1965     243.3       27          none   |================================|
     102.259     1965     243.3       27          none   |================================|
     152.959     1635     338.4       36    SwPowerCap   |===========================     |
     203.958     1635     338.4       36    SwPowerCap   |===========================     |
     254.639     1657     417.7       37    SwPowerCap   |===========================     |
     305.537     1657     417.7       37    SwPowerCap   |===========================     |
Average Runtime: 15.6646 us
Average Throughput: 1096.73 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 305.271 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 242 J (avg 792.7 W over window)
SM Clock: avg 1793.5 MHz sd 171.8 MHz min 1612 MHz max 1965 MHz
Power: avg 325.4 W min 238.514 W max 439.378 W
Temp: avg 38.2 C min 32 C max 43 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.441     1965     238.5       32          none   |================================|
      52.124     1965     277.5       36          none   |================================|
     103.033     1965     277.5       36          none   |================================|
     153.296     1612     359.6       41    SwPowerCap   |==========================      |
     204.216     1612     359.6       41    SwPowerCap   |==========================      |
     254.390     1642     439.4       43    SwPowerCap   |===========================     |
Average Runtime: 15.5194 us
Average Throughput: 1107 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
cuBLASLt M 2048 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 306.360 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 300 J (avg 981.0 W over window)
SM Clock: avg 1804.8 MHz sd 160.2 MHz min 1642 MHz max 1965 MHz
Power: avg 306.1 W min 211.642 W max 426.177 W
Temp: avg 36.2 C min 29 C max 40 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.227     1965     211.6       29          none   |================================|
      52.093     1965     256.8       36          none   |================================|
     102.911     1965     256.8       36          none   |================================|
     153.797     1642     342.7       38    SwPowerCap   |===========================     |
     204.592     1642     342.7       38    SwPowerCap   |===========================     |
     255.439     1650     426.2       40    SwPowerCap   |===========================     |
Average Runtime: 15.5055 us
Average Throughput: 1107.98 TFLOP/s
```

</details>

### 4096x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 2120.413 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2111 J (avg 995.7 W over window)
SM Clock: avg 1473.4 MHz sd 138.3 MHz min 1380 MHz max 1965 MHz
Power: avg 798.1 W min 247.076 W max 1009.38 W
Temp: avg 49.0 C min 34 C max 52 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.254     1965     247.1       35          none   |================================|
      51.973     1965     271.3       34          none   |================================|
     102.215     1965     271.3       34          none   |================================|
     152.862     1462     362.6       44    SwPowerCap   |========================        |
     203.359     1462     362.6       44    SwPowerCap   |========================        |
     253.990     1470     437.7       45    SwPowerCap   |========================        |
     304.370     1470     437.7       45    SwPowerCap   |========================        |
     355.486     1477     516.8       47    SwPowerCap   |========================        |
     405.869     1477     516.8       47    SwPowerCap   |========================        |
     456.255     1470     591.5       48    SwPowerCap   |========================        |
     506.377     1470     591.5       48    SwPowerCap   |========================        |
     556.939     1380     669.7       49    SwPowerCap   |======================          |
     607.171     1380     669.7       49    SwPowerCap   |======================          |
     657.687     1380     738.6       49    SwPowerCap   |======================          |
     708.133     1380     738.6       49    SwPowerCap   |======================          |
     758.434     1432     808.6       50    SwPowerCap   |=======================         |
     809.101     1432     808.6       50    SwPowerCap   |=======================         |
     859.352     1432     883.7       50    SwPowerCap   |=======================         |
     909.660     1432     883.7       50    SwPowerCap   |=======================         |
     959.987     1440     957.3       51    SwPowerCap   |=======================         |
    1010.228     1440     957.3       51    SwPowerCap   |=======================         |
    1060.865     1447    1009.4       51    SwPowerCap   |========================        |
    1111.293     1447    1009.4       51    SwPowerCap   |========================        |
    1161.693     1432     998.9       51    SwPowerCap   |=======================         |
    1211.835     1432     998.9       51    SwPowerCap   |=======================         |
    1262.412     1432     995.1       52    SwPowerCap   |=======================         |
    1312.689     1432     995.1       52    SwPowerCap   |=======================         |
    1363.051     1432     989.1       52    SwPowerCap   |=======================         |
    1413.329     1432     989.1       52    SwPowerCap   |=======================         |
    1464.934     1432     984.6       52    SwPowerCap   |=======================         |
    1515.353     1432     984.6       52    SwPowerCap   |=======================         |
    1565.905     1432     981.4       52    SwPowerCap   |=======================         |
    1616.250     1432     981.4       52    SwPowerCap   |=======================         |
    1666.965     1432     985.6       52    SwPowerCap   |=======================         |
    1717.350     1432     985.6       52    SwPowerCap   |=======================         |
    1767.782     1432     987.8       52    SwPowerCap   |=======================         |
    1818.244     1432     987.8       52    SwPowerCap   |=======================         |
    1868.536     1432     987.5       52    SwPowerCap   |=======================         |
    1918.836     1432     987.5       52    SwPowerCap   |=======================         |
    1969.188     1432     986.7       52    SwPowerCap   |=======================         |
    2019.447     1432     986.7       52    SwPowerCap   |=======================         |
    2070.268     1432     985.5       52    SwPowerCap   |=======================         |
Average Runtime: 105.474 us
Average Throughput: 1303.06 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 2137.936 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2080 J (avg 973.1 W over window)
SM Clock: avg 1486.1 MHz sd 133.9 MHz min 1432 MHz max 1965 MHz
Power: avg 796.4 W min 249.985 W max 1001.86 W
Temp: avg 57.5 C min 44 C max 61 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.121     1965     250.0       44          none   |================================|
      51.170     1965     277.5       44          none   |================================|
     102.056     1965     277.5       44          none   |================================|
     152.938     1470     361.0       53    SwPowerCap   |========================        |
     203.879     1470     361.0       53    SwPowerCap   |========================        |
     254.778     1485     439.4       55    SwPowerCap   |========================        |
     305.675     1485     439.4       55    SwPowerCap   |========================        |
     356.530     1477     517.0       56    SwPowerCap   |========================        |
     407.493     1477     517.0       56    SwPowerCap   |========================        |
     458.295     1492     596.0       57    SwPowerCap   |========================        |
     509.200     1492     596.0       57    SwPowerCap   |========================        |
     560.051     1432     667.0       58    SwPowerCap   |=======================         |
     611.006     1432     667.0       58    SwPowerCap   |=======================         |
     661.906     1440     737.0       58    SwPowerCap   |=======================         |
     712.827     1440     737.0       58    SwPowerCap   |=======================         |
     763.731     1432     798.6       58    SwPowerCap   |=======================         |
     814.607     1432     798.6       58    SwPowerCap   |=======================         |
     865.509     1447     882.0       59    SwPowerCap   |========================        |
     916.342     1447     882.0       59    SwPowerCap   |========================        |
     967.232     1447     941.5       59    SwPowerCap   |========================        |
    1018.250     1447     941.5       59    SwPowerCap   |========================        |
    1069.157     1447    1001.9       59    SwPowerCap   |========================        |
    1120.053     1447    1001.9       59    SwPowerCap   |========================        |
    1170.979     1447     994.8       59    SwPowerCap   |========================        |
    1221.907     1447     994.8       59    SwPowerCap   |========================        |
    1272.799     1440     991.1       60    SwPowerCap   |=======================         |
    1323.731     1440     991.1       60    SwPowerCap   |=======================         |
    1374.591     1440     986.6       60    SwPowerCap   |=======================         |
    1425.513     1440     986.6       60    SwPowerCap   |=======================         |
    1476.327     1432     982.6       60    SwPowerCap   |=======================         |
    1527.257     1432     982.6       60    SwPowerCap   |=======================         |
    1578.060     1447     982.1       60    SwPowerCap   |========================        |
    1628.950     1447     982.1       60    SwPowerCap   |========================        |
    1679.865     1447     986.5       60    SwPowerCap   |========================        |
    1730.757     1447     986.5       60    SwPowerCap   |========================        |
    1781.647     1440     987.6       60    SwPowerCap   |=======================         |
    1832.524     1447     987.6       60    SwPowerCap   |========================        |
    1883.421     1447     987.9       60    SwPowerCap   |========================        |
    1934.196     1440     987.9       60    SwPowerCap   |=======================         |
    1985.060     1440     987.8       60    SwPowerCap   |=======================         |
    2036.064     1432     987.5       61    SwPowerCap   |=======================         |
    2086.891     1432     987.5       61    SwPowerCap   |=======================         |
Average Runtime: 106.927 us
Average Throughput: 1285.35 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 2181.115 ms (43 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2122 J (avg 973.3 W over window)
SM Clock: avg 1483.4 MHz sd 123.4 MHz min 1365 MHz max 1965 MHz
Power: avg 798.3 W min 248.585 W max 994.283 W
Temp: avg 52.0 C min 38 C max 55 C
Throttle: SwPowerCap

Trace (43 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.144     1965     248.6       38          none   |================================|
      51.588     1890     281.6       38          none   |=============================== |
     102.625     1890     281.6       38          none   |=============================== |
     153.405     1462     368.3       48    SwPowerCap   |========================        |
     203.439     1462     368.3       48    SwPowerCap   |========================        |
     254.267     1485     441.0       49    SwPowerCap   |========================        |
     305.245     1485     441.0       49    SwPowerCap   |========================        |
     356.099     1492     518.6       50    SwPowerCap   |========================        |
     406.979     1492     518.6       50    SwPowerCap   |========================        |
     457.839     1492     596.2       52    SwPowerCap   |========================        |
     508.859     1492     596.2       52    SwPowerCap   |========================        |
     559.748     1365     665.3       52    SwPowerCap   |======================          |
     609.822     1365     665.3       52    SwPowerCap   |======================          |
     660.710     1365     734.6       52    SwPowerCap   |======================          |
     710.935     1365     734.6       52    SwPowerCap   |======================          |
     761.800     1485     808.1       53    SwPowerCap   |========================        |
     811.872     1485     808.1       53    SwPowerCap   |========================        |
     862.682     1462     882.2       53    SwPowerCap   |========================        |
     912.759     1462     882.2       53    SwPowerCap   |========================        |
     963.519     1440     953.5       54    SwPowerCap   |=======================         |
    1014.541     1440     953.5       54    SwPowerCap   |=======================         |
    1065.157     1477     994.3       54    SwPowerCap   |========================        |
    1116.188     1477     994.3       54    SwPowerCap   |========================        |
    1166.946     1440     987.8       54    SwPowerCap   |=======================         |
    1217.976     1440     987.8       54    SwPowerCap   |=======================         |
    1268.610     1477     980.6       54    SwPowerCap   |========================        |
    1319.402     1477     980.6       54    SwPowerCap   |========================        |
    1369.982     1485     979.4       54    SwPowerCap   |========================        |
    1420.713     1485     979.4       54    SwPowerCap   |========================        |
    1471.390     1432     976.1       55    SwPowerCap   |=======================         |
    1522.360     1432     976.1       55    SwPowerCap   |=======================         |
    1573.048     1432     975.9       54    SwPowerCap   |=======================         |
    1623.998     1432     975.9       54    SwPowerCap   |=======================         |
    1674.705     1440     977.9       54    SwPowerCap   |=======================         |
    1724.761     1440     977.9       54    SwPowerCap   |=======================         |
    1775.524     1440     980.7       55    SwPowerCap   |=======================         |
    1826.618     1440     980.7       55    SwPowerCap   |=======================         |
    1877.381     1440     979.2       55    SwPowerCap   |=======================         |
    1927.423     1440     979.2       55    SwPowerCap   |=======================         |
    1978.273     1470     978.1       55    SwPowerCap   |========================        |
    2028.547     1470     978.1       55    SwPowerCap   |========================        |
    2079.409     1440     979.4       55    SwPowerCap   |=======================         |
    2130.493     1440     979.4       55    SwPowerCap   |=======================         |
Average Runtime: 107.3 us
Average Throughput: 1280.89 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 2138.347 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2144 J (avg 1003.0 W over window)
SM Clock: avg 1480.0 MHz sd 158.4 MHz min 1410 MHz max 1965 MHz
Power: avg 798.6 W min 263.915 W max 996.946 W
Temp: avg 53.4 C min 41 C max 56 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.160     1965     263.9       41          none   |================================|
      52.013     1965     263.9       41          none   |================================|
     102.973     1965     333.9       41          none   |================================|
     153.885     1965     333.9       41          none   |================================|
     204.818     1447     394.3       50    SwPowerCap   |========================        |
     255.641     1447     394.3       50    SwPowerCap   |========================        |
     306.544     1470     480.7       51    SwPowerCap   |========================        |
     357.334     1470     480.7       51    SwPowerCap   |========================        |
     408.250     1447     545.6       53    SwPowerCap   |========================        |
     459.057     1447     545.6       53    SwPowerCap   |========================        |
     509.942     1477     627.2       54    SwPowerCap   |========================        |
     560.869     1477     627.2       54    SwPowerCap   |========================        |
     611.832     1432     694.8       54    SwPowerCap   |=======================         |
     662.817     1432     694.8       54    SwPowerCap   |=======================         |
     713.738     1432     765.0       54    SwPowerCap   |=======================         |
     764.630     1432     765.0       54    SwPowerCap   |=======================         |
     815.458     1425     848.1       54    SwPowerCap   |=======================         |
     866.376     1425     848.1       54    SwPowerCap   |=======================         |
     917.200     1417     920.0       55    SwPowerCap   |=======================         |
     968.113     1417     920.0       55    SwPowerCap   |=======================         |
    1018.954     1432     992.3       55    SwPowerCap   |=======================         |
    1069.872     1432     992.3       55    SwPowerCap   |=======================         |
    1120.801     1432     996.9       55    SwPowerCap   |=======================         |
    1171.731     1410     996.9       55    SwPowerCap   |=======================         |
    1222.679     1410     993.8       55    SwPowerCap   |=======================         |
    1273.517     1432     994.9       56    SwPowerCap   |=======================         |
    1324.479     1432     994.9       56    SwPowerCap   |=======================         |
    1375.266     1410     992.1       56    SwPowerCap   |=======================         |
    1426.183     1410     992.1       56    SwPowerCap   |=======================         |
    1477.021     1410     986.8       56    SwPowerCap   |=======================         |
    1527.940     1410     986.8       56    SwPowerCap   |=======================         |
    1578.800     1410     985.3       56    SwPowerCap   |=======================         |
    1629.675     1410     985.3       56    SwPowerCap   |=======================         |
    1680.743     1425     986.0       56    SwPowerCap   |=======================         |
    1731.674     1425     986.0       56    SwPowerCap   |=======================         |
    1782.570     1410     990.0       56    SwPowerCap   |=======================         |
    1833.370     1410     990.0       56    SwPowerCap   |=======================         |
    1884.265     1425     990.3       56    SwPowerCap   |=======================         |
    1935.028     1425     990.3       56    SwPowerCap   |=======================         |
    1985.858     1417     990.3       56    SwPowerCap   |=======================         |
    2036.688     1417     990.3       56    SwPowerCap   |=======================         |
    2087.449     1410     989.7       56    SwPowerCap   |=======================         |
Average Runtime: 106.814 us
Average Throughput: 1286.71 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 2135.255 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2063 J (avg 966.6 W over window)
SM Clock: avg 1511.5 MHz sd 126.9 MHz min 1432 MHz max 1965 MHz
Power: avg 791.1 W min 254.303 W max 1007.25 W
Temp: avg 50.8 C min 37 C max 55 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.179     1965     254.6       37          none   |================================|
      51.277     1965     254.3       37          none   |================================|
     102.120     1965     254.3       37          none   |================================|
     153.104     1507     343.3       44    SwPowerCap   |=========================       |
     203.796     1507     343.3       44    SwPowerCap   |=========================       |
     254.742     1492     419.4       47    SwPowerCap   |========================        |
     305.488     1492     419.4       47    SwPowerCap   |========================        |
     356.486     1507     495.3       48    SwPowerCap   |=========================       |
     407.274     1507     495.3       48    SwPowerCap   |=========================       |
     458.202     1507     571.2       50    SwPowerCap   |=========================       |
     509.116     1507     571.2       50    SwPowerCap   |=========================       |
     560.034     1432     643.4       50    SwPowerCap   |=======================         |
     610.810     1432     643.4       50    SwPowerCap   |=======================         |
     661.680     1462     714.1       51    SwPowerCap   |========================        |
     712.439     1462     714.1       51    SwPowerCap   |========================        |
     763.291     1462     787.6       51    SwPowerCap   |========================        |
     814.118     1485     787.6       51    SwPowerCap   |========================        |
     864.976     1485     861.2       52    SwPowerCap   |========================        |
     915.736     1485     933.4       52    SwPowerCap   |========================        |
     966.714     1485     933.4       52    SwPowerCap   |========================        |
    1017.472     1485    1007.3       53    SwPowerCap   |========================        |
    1068.453     1485    1007.3       53    SwPowerCap   |========================        |
    1119.168     1470     993.0       53    SwPowerCap   |========================        |
    1170.061     1470     993.0       53    SwPowerCap   |========================        |
    1220.782     1470     991.6       53    SwPowerCap   |========================        |
    1271.675     1470     991.6       53    SwPowerCap   |========================        |
    1322.357     1470     987.9       53    SwPowerCap   |========================        |
    1373.294     1470     987.9       53    SwPowerCap   |========================        |
    1423.977     1470     985.1       54    SwPowerCap   |========================        |
    1474.842     1470     985.1       54    SwPowerCap   |========================        |
    1525.768     1470     985.7       54    SwPowerCap   |========================        |
    1576.662     1470     985.7       54    SwPowerCap   |========================        |
    1627.359     1470     987.3       54    SwPowerCap   |========================        |
    1678.160     1470     987.3       54    SwPowerCap   |========================        |
    1728.902     1470     988.3       54    SwPowerCap   |========================        |
    1779.719     1470     988.3       54    SwPowerCap   |========================        |
    1830.437     1470     989.2       54    SwPowerCap   |========================        |
    1881.295     1470     989.2       54    SwPowerCap   |========================        |
    1932.032     1470     988.8       55    SwPowerCap   |========================        |
    1982.974     1470     988.8       55    SwPowerCap   |========================        |
    2033.722     1470     988.5       55    SwPowerCap   |========================        |
    2084.674     1470     988.5       55    SwPowerCap   |========================        |
Average Runtime: 105.788 us
Average Throughput: 1299.19 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 2084.652 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2057 J (avg 986.7 W over window)
SM Clock: avg 1508.7 MHz sd 129.6 MHz min 1410 MHz max 1965 MHz
Power: avg 798.1 W min 246.348 W max 1003.1 W
Temp: avg 45.8 C min 31 C max 49 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.159     1965     246.3       31          none   |================================|
      51.734     1965     246.3       31          none   |================================|
     102.767     1965     295.0       41          none   |================================|
     153.595     1492     295.0       41          none   |========================        |
     203.715     1492     375.8       41    SwPowerCap   |========================        |
     254.542     1507     437.4       43    SwPowerCap   |=========================       |
     305.630     1507     437.4       43    SwPowerCap   |=========================       |
     356.442     1500     532.7       44    SwPowerCap   |========================        |
     407.397     1500     532.7       44    SwPowerCap   |========================        |
     458.243     1500     611.7       45    SwPowerCap   |========================        |
     509.125     1500     611.7       45    SwPowerCap   |========================        |
     559.965     1410     682.3       45    SwPowerCap   |=======================         |
     610.889     1410     682.3       45    SwPowerCap   |=======================         |
     661.719     1462     755.5       46    SwPowerCap   |========================        |
     712.734     1462     755.5       46    SwPowerCap   |========================        |
     763.563     1470     827.8       46    SwPowerCap   |========================        |
     814.629     1470     827.8       46    SwPowerCap   |========================        |
     865.445     1470     901.6       47    SwPowerCap   |========================        |
     916.517     1470     901.6       47    SwPowerCap   |========================        |
     967.300     1470     976.0       47    SwPowerCap   |========================        |
    1018.373     1470     976.0       47    SwPowerCap   |========================        |
    1069.161     1470    1003.1       47    SwPowerCap   |========================        |
    1120.227     1470    1003.1       47    SwPowerCap   |========================        |
    1171.164     1470     997.4       48    SwPowerCap   |========================        |
    1221.219     1470     997.4       48    SwPowerCap   |========================        |
    1272.031     1462     993.4       48    SwPowerCap   |========================        |
    1322.080     1462     993.4       48    SwPowerCap   |========================        |
    1372.894     1477     988.8       48    SwPowerCap   |========================        |
    1423.873     1477     988.8       48    SwPowerCap   |========================        |
    1474.688     1470     985.8       48    SwPowerCap   |========================        |
    1525.628     1470     985.8       48    SwPowerCap   |========================        |
    1576.465     1470     986.9       48    SwPowerCap   |========================        |
    1627.409     1470     986.9       48    SwPowerCap   |========================        |
    1678.239     1470     987.2       49    SwPowerCap   |========================        |
    1729.219     1470     987.2       49    SwPowerCap   |========================        |
    1780.032     1470     988.2       49    SwPowerCap   |========================        |
    1831.097     1470     988.2       49    SwPowerCap   |========================        |
    1881.926     1470     988.1       49    SwPowerCap   |========================        |
    1931.982     1470     988.1       49    SwPowerCap   |========================        |
    1982.834     1470     987.2       49    SwPowerCap   |========================        |
    2033.916     1470     987.2       49    SwPowerCap   |========================        |
Average Runtime: 105.1 us
Average Throughput: 1307.7 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 2086.599 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2028 J (avg 972.0 W over window)
SM Clock: avg 1476.8 MHz sd 113.5 MHz min 1410 MHz max 1965 MHz
Power: avg 791.0 W min 246.745 W max 1005.15 W
Temp: avg 43.6 C min 30 C max 47 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.138     1965     246.7       30          none   |================================|
      51.900     1965     246.7       30          none   |================================|
     102.878     1537     313.8       31          none   |=========================       |
     153.908     1537     313.8       31          none   |=========================       |
     204.681     1485     392.0       40    SwPowerCap   |========================        |
     255.751     1485     392.0       40    SwPowerCap   |========================        |
     306.508     1477     471.4       42    SwPowerCap   |========================        |
     357.485     1477     471.4       42    SwPowerCap   |========================        |
     408.250     1477     547.7       43    SwPowerCap   |========================        |
     459.173     1477     547.7       43    SwPowerCap   |========================        |
     509.932     1410     622.2       44    SwPowerCap   |=======================         |
     560.935     1410     622.2       44    SwPowerCap   |=======================         |
     611.675     1440     694.6       44    SwPowerCap   |=======================         |
     661.706     1440     694.6       44    SwPowerCap   |=======================         |
     712.467     1447     768.7       44    SwPowerCap   |========================        |
     763.517     1447     768.7       44    SwPowerCap   |========================        |
     814.292     1447     830.3       45    SwPowerCap   |========================        |
     865.365     1447     830.3       45    SwPowerCap   |========================        |
     916.129     1447     915.9       45    SwPowerCap   |========================        |
     967.079     1447     915.9       45    SwPowerCap   |========================        |
    1017.800     1440    1005.1       45    SwPowerCap   |=======================         |
    1068.735     1440    1005.1       45    SwPowerCap   |=======================         |
    1119.606     1447     996.3       46    SwPowerCap   |========================        |
    1170.545     1447     996.3       46    SwPowerCap   |========================        |
    1221.302     1447     996.2       46    SwPowerCap   |========================        |
    1272.352     1447     996.2       46    SwPowerCap   |========================        |
    1323.118     1447     990.6       46    SwPowerCap   |========================        |
    1374.083     1447     990.6       46    SwPowerCap   |========================        |
    1424.866     1447     987.3       46    SwPowerCap   |========================        |
    1475.833     1447     987.3       46    SwPowerCap   |========================        |
    1526.615     1425     987.1       46    SwPowerCap   |=======================         |
    1577.629     1425     987.1       46    SwPowerCap   |=======================         |
    1628.399     1425     988.4       46    SwPowerCap   |=======================         |
    1679.444     1425     988.4       46    SwPowerCap   |=======================         |
    1730.189     1447     988.7       47    SwPowerCap   |========================        |
    1781.232     1447     988.7       47    SwPowerCap   |========================        |
    1832.005     1447     989.9       47    SwPowerCap   |========================        |
    1883.007     1447     989.9       47    SwPowerCap   |========================        |
    1933.761     1447     988.8       47    SwPowerCap   |========================        |
    1984.626     1447     988.8       47    SwPowerCap   |========================        |
    2035.472     1447     987.8       47    SwPowerCap   |========================        |
Average Runtime: 104.654 us
Average Throughput: 1313.27 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 2146.960 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2139 J (avg 996.4 W over window)
SM Clock: avg 1508.6 MHz sd 133.9 MHz min 1440 MHz max 1965 MHz
Power: avg 794.3 W min 246.044 W max 1002.34 W
Temp: avg 41.5 C min 28 C max 45 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.145     1965     246.0       28          none   |================================|
      54.114     1965     246.0       28          none   |================================|
     105.897     1867     298.8       28          none   |==============================  |
     157.014     1867     298.8       28          none   |==============================  |
     207.719     1500     379.5       38    SwPowerCap   |========================        |
     258.688     1500     379.5       38    SwPowerCap   |========================        |
     309.342     1492     457.4       39    SwPowerCap   |========================        |
     360.201     1492     457.4       39    SwPowerCap   |========================        |
     410.894     1500     537.3       40    SwPowerCap   |========================        |
     465.748     1500     537.3       40    SwPowerCap   |========================        |
     516.398     1462     611.0       41    SwPowerCap   |========================        |
     567.314     1447     611.0       41    SwPowerCap   |========================        |
     618.013     1447     682.6       41    SwPowerCap   |========================        |
     669.005     1455     682.6       41    SwPowerCap   |========================        |
     719.667     1455     756.3       42    SwPowerCap   |========================        |
     770.705     1455     828.6       42    SwPowerCap   |========================        |
     821.378     1455     828.6       42    SwPowerCap   |========================        |
     872.277     1477     903.9       43    SwPowerCap   |========================        |
     922.984     1477     903.9       43    SwPowerCap   |========================        |
     973.922     1440     978.8       44    SwPowerCap   |=======================         |
    1024.587     1440     978.8       44    SwPowerCap   |=======================         |
    1075.578     1462    1002.3       43    SwPowerCap   |========================        |
    1126.271     1462    1002.3       43    SwPowerCap   |========================        |
    1177.253     1462     996.5       44    SwPowerCap   |========================        |
    1227.897     1462     996.5       44    SwPowerCap   |========================        |
    1278.802     1462     991.2       44    SwPowerCap   |========================        |
    1330.403     1462     991.2       44    SwPowerCap   |========================        |
    1381.189     1455     983.6       44    SwPowerCap   |========================        |
    1431.899     1455     983.6       44    SwPowerCap   |========================        |
    1482.650     1455     982.7       44    SwPowerCap   |========================        |
    1533.304     1455     982.7       44    SwPowerCap   |========================        |
    1584.114     1470     983.5       45    SwPowerCap   |========================        |
    1634.850     1470     983.5       45    SwPowerCap   |========================        |
    1685.838     1470     986.2       45    SwPowerCap   |========================        |
    1736.536     1470     986.2       45    SwPowerCap   |========================        |
    1787.497     1470     987.5       45    SwPowerCap   |========================        |
    1838.116     1470     987.5       45    SwPowerCap   |========================        |
    1889.071     1455     988.0       45    SwPowerCap   |========================        |
    1939.873     1455     988.0       45    SwPowerCap   |========================        |
    1990.762     1455     985.1       45    SwPowerCap   |========================        |
    2041.402     1455     985.1       45    SwPowerCap   |========================        |
    2092.222     1470     984.7       45    SwPowerCap   |========================        |
Average Runtime: 106.645 us
Average Throughput: 1288.75 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 2127.234 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2126 J (avg 999.9 W over window)
SM Clock: avg 1499.1 MHz sd 151.9 MHz min 1417 MHz max 1965 MHz
Power: avg 784.5 W min 246.677 W max 996.318 W
Temp: avg 47.1 C min 33 C max 51 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.308     1965     246.7       33          none   |================================|
      51.450     1965     246.7       33          none   |================================|
     102.163     1965     290.1       40          none   |================================|
     152.477     1965     290.1       40          none   |================================|
     202.848     1447     369.7       42    SwPowerCap   |========================        |
     253.425     1447     369.7       42    SwPowerCap   |========================        |
     304.296     1500     446.1       44    SwPowerCap   |========================        |
     354.569     1500     446.1       44    SwPowerCap   |========================        |
     405.234     1470     529.4       45    SwPowerCap   |========================        |
     455.479     1470     529.4       45    SwPowerCap   |========================        |
     505.942     1417     604.7       46    SwPowerCap   |=======================         |
     556.373     1417     604.7       46    SwPowerCap   |=======================         |
     606.828     1432     674.9       46    SwPowerCap   |=======================         |
     657.091     1432     674.9       46    SwPowerCap   |=======================         |
     707.559     1447     742.5       47    SwPowerCap   |========================        |
     757.963     1447     742.5       47    SwPowerCap   |========================        |
     808.386     1455     816.9       47    SwPowerCap   |========================        |
     858.569     1455     816.9       47    SwPowerCap   |========================        |
     908.982     1447     892.4       48    SwPowerCap   |========================        |
     959.228     1447     892.4       48    SwPowerCap   |========================        |
    1009.658     1455     965.6       49    SwPowerCap   |========================        |
    1059.810     1455     965.6       49    SwPowerCap   |========================        |
    1110.232     1455     996.3       49    SwPowerCap   |========================        |
    1160.548     1455     996.3       49    SwPowerCap   |========================        |
    1211.098     1455     993.4       49    SwPowerCap   |========================        |
    1261.466     1447     993.4       49    SwPowerCap   |========================        |
    1311.904     1447     990.3       50    SwPowerCap   |========================        |
    1362.390     1447     990.3       50    SwPowerCap   |========================        |
    1412.904     1447     985.4       50    SwPowerCap   |========================        |
    1463.501     1447     985.7       50    SwPowerCap   |========================        |
    1513.956     1447     985.7       50    SwPowerCap   |========================        |
    1564.466     1447     987.1       50    SwPowerCap   |========================        |
    1614.856     1447     987.1       50    SwPowerCap   |========================        |
    1665.458     1447     988.9       51    SwPowerCap   |========================        |
    1716.273     1447     988.9       51    SwPowerCap   |========================        |
    1766.989     1447     989.9       51    SwPowerCap   |========================        |
    1817.564     1447     989.9       51    SwPowerCap   |========================        |
    1867.857     1447     988.3       51    SwPowerCap   |========================        |
    1918.358     1447     988.3       51    SwPowerCap   |========================        |
    1969.311     1447     988.0       51    SwPowerCap   |========================        |
    2020.440     1447     988.0       51    SwPowerCap   |========================        |
    2076.657     1447     987.8       51    SwPowerCap   |========================        |
Average Runtime: 106.177 us
Average Throughput: 1294.43 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 0: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 2136.069 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2111 J (avg 988.3 W over window)
SM Clock: avg 1494.9 MHz sd 108.2 MHz min 1432 MHz max 1965 MHz
Power: avg 791.3 W min 243.388 W max 996.642 W
Temp: avg 43.7 C min 30 C max 46 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.129     1965     243.4       30          none   |================================|
      52.544     1965     243.4       30          none   |================================|
     103.430     1567     311.0       40          none   |==========================      |
     154.212     1567     311.0       40          none   |==========================      |
     204.992     1492     388.5       40    SwPowerCap   |========================        |
     255.753     1492     388.5       40    SwPowerCap   |========================        |
     306.616     1507     469.4       42    SwPowerCap   |=========================       |
     358.453     1507     469.4       42    SwPowerCap   |=========================       |
     409.151     1477     545.7       43    SwPowerCap   |========================        |
     459.949     1477     545.7       43    SwPowerCap   |========================        |
     510.545     1462     621.3       43    SwPowerCap   |========================        |
     561.259     1462     621.3       43    SwPowerCap   |========================        |
     611.943     1432     693.7       43    SwPowerCap   |=======================         |
     662.545     1432     693.7       43    SwPowerCap   |=======================         |
     713.332     1462     763.8       44    SwPowerCap   |========================        |
     764.084     1462     763.8       44    SwPowerCap   |========================        |
     814.887     1462     836.6       44    SwPowerCap   |========================        |
     865.704     1462     836.6       44    SwPowerCap   |========================        |
     916.504     1477     913.5       45    SwPowerCap   |========================        |
     968.344     1477     913.5       45    SwPowerCap   |========================        |
    1019.192     1462     986.6       45    SwPowerCap   |========================        |
    1070.210     1462     986.6       45    SwPowerCap   |========================        |
    1120.953     1462     996.6       45    SwPowerCap   |========================        |
    1171.719     1462     996.6       45    SwPowerCap   |========================        |
    1222.527     1462     989.9       45    SwPowerCap   |========================        |
    1273.326     1462     989.9       45    SwPowerCap   |========================        |
    1324.049     1462     988.0       46    SwPowerCap   |========================        |
    1374.862     1462     988.0       46    SwPowerCap   |========================        |
    1425.481     1462     982.1       46    SwPowerCap   |========================        |
    1476.301     1462     982.1       46    SwPowerCap   |========================        |
    1526.996     1462     979.6       46    SwPowerCap   |========================        |
    1577.912     1462     980.6       46    SwPowerCap   |========================        |
    1628.548     1462     980.6       46    SwPowerCap   |========================        |
    1679.424     1462     981.5       46    SwPowerCap   |========================        |
    1729.996     1462     981.5       46    SwPowerCap   |========================        |
    1780.874     1470     983.0       46    SwPowerCap   |========================        |
    1831.555     1470     983.0       46    SwPowerCap   |========================        |
    1882.470     1462     981.6       46    SwPowerCap   |========================        |
    1933.047     1462     981.6       46    SwPowerCap   |========================        |
    1983.933     1462     980.6       46    SwPowerCap   |========================        |
    2034.619     1462     980.6       46    SwPowerCap   |========================        |
    2085.543     1462     979.5       46    SwPowerCap   |========================        |
Average Runtime: 106.407 us
Average Throughput: 1291.64 TFLOP/s
```

</details>

### 8192x8192x8192

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 8192 * 8192
Die SMs: 76 / 72, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 76: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
cuBLASLt M 4096 SMs 72: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 4073.940 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4011 J (avg 984.6 W over window)
SM Clock: avg 1355.7 MHz sd 144.4 MHz min 1275 MHz max 1965 MHz
Power: avg 882.0 W min 249.619 W max 1012.84 W
Temp: avg 50.8 C min 36 C max 53 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.289     1965     249.6       36          none   |================================|
      51.820     1965     249.6       36          none   |================================|
     102.545     1965     292.1       41          none   |================================|
     152.949     1965     292.1       41          none   |================================|
     203.627     1350     376.0       45    SwPowerCap   |======================          |
     254.114     1350     376.0       45    SwPowerCap   |======================          |
     304.617     1327     450.5       47    SwPowerCap   |======================          |
     355.268     1327     450.5       47    SwPowerCap   |======================          |
     406.119     1327     532.7       48    SwPowerCap   |======================          |
     456.507     1327     532.7       48    SwPowerCap   |======================          |
     506.964     1297     610.8       48    SwPowerCap   |=====================           |
     557.575     1297     610.8       48    SwPowerCap   |=====================           |
     607.841     1305     679.4       49    SwPowerCap   |=====================           |
     658.419     1305     679.4       49    SwPowerCap   |=====================           |
     708.920     1365     754.8       50    SwPowerCap   |======================          |
     759.837     1365     754.8       50    SwPowerCap   |======================          |
     810.561     1380     829.2       51    SwPowerCap   |======================          |
     861.031     1380     829.2       51    SwPowerCap   |======================          |
     915.962     1297     891.3       50    SwPowerCap   |=====================           |
     966.676     1290     963.1       51    SwPowerCap   |=====================           |
    1017.268     1290     963.1       51    SwPowerCap   |=====================           |
    1067.982     1365    1012.8       51    SwPowerCap   |======================          |
    1118.742     1365    1012.8       51    SwPowerCap   |======================          |
    1169.152     1357     998.3       51    SwPowerCap   |======================          |
    1220.594     1357     998.3       51    SwPowerCap   |======================          |
    1270.915     1342     993.0       51    SwPowerCap   |======================          |
    1321.019     1342     993.0       51    SwPowerCap   |======================          |
    1371.581     1335     988.1       51    SwPowerCap   |======================          |
    1421.931     1335     988.1       51    SwPowerCap   |======================          |
    1472.421     1327     982.4       51    SwPowerCap   |======================          |
    1533.841     1327     982.4       51    SwPowerCap   |======================          |
    1584.819     1342     985.6       52    SwPowerCap   |======================          |
    1640.334     1342     985.6       52    SwPowerCap   |======================          |
    1692.003     1372     987.2       52    SwPowerCap   |======================          |
    1745.208     1372     987.2       52    SwPowerCap   |======================          |
    1796.184     1372     986.5       52    SwPowerCap   |======================          |
    1846.549     1372     986.5       52    SwPowerCap   |======================          |
    1897.663     1327     986.7       52    SwPowerCap   |======================          |
    1948.178     1327     986.7       52    SwPowerCap   |======================          |
    1999.044     1297     988.4       53    SwPowerCap   |=====================           |
    2049.595     1297     988.4       53    SwPowerCap   |=====================           |
    2100.521     1290     987.7       52    SwPowerCap   |=====================           |
    2151.056     1290     987.7       52    SwPowerCap   |=====================           |
    2202.079     1297     987.0       52    SwPowerCap   |=====================           |
    2252.556     1297     987.0       52    SwPowerCap   |=====================           |
    2303.216     1297     988.2       52    SwPowerCap   |=====================           |
    2353.326     1297     988.2       52    SwPowerCap   |=====================           |
    2403.946     1297     988.1       52    SwPowerCap   |=====================           |
    2454.319     1297     988.1       52    SwPowerCap   |=====================           |
    2505.434     1365     988.6       52    SwPowerCap   |======================          |
    2555.780     1365     988.6       52    SwPowerCap   |======================          |
    2606.420     1275     990.8       53    SwPowerCap   |=====================           |
    2656.791     1275     990.8       53    SwPowerCap   |=====================           |
    2707.249     1290     989.5       53    SwPowerCap   |=====================           |
    2757.571     1290     989.5       53    SwPowerCap   |=====================           |
    2808.139     1290     984.8       53    SwPowerCap   |=====================           |
    2858.249     1290     984.8       53    SwPowerCap   |=====================           |
    2908.906     1275     983.6       53    SwPowerCap   |=====================           |
    2959.361     1275     983.6       53    SwPowerCap   |=====================           |
    3010.079     1275     981.0       53    SwPowerCap   |=====================           |
    3060.383     1275     981.0       53    SwPowerCap   |=====================           |
    3110.989     1365     982.5       52    SwPowerCap   |======================          |
    3161.373     1365     982.5       52    SwPowerCap   |======================          |
    3212.337     1312     982.3       53    SwPowerCap   |=====================           |
    3262.568     1312     982.3       53    SwPowerCap   |=====================           |
    3314.561     1372     986.9       53    SwPowerCap   |======================          |
    3365.848     1312     986.3       53    SwPowerCap   |=====================           |
    3464.378     1380     986.3       53    SwPowerCap   |======================          |
    3514.807     1380     987.5       53    SwPowerCap   |======================          |
    3565.451     1290     987.5       53    SwPowerCap   |=====================           |
    3615.755     1290     986.2       53    SwPowerCap   |=====================           |
    3666.036     1327     986.2       53    SwPowerCap   |======================          |
    3718.032     1327     986.4       53    SwPowerCap   |======================          |
    3768.695     1290     987.1       53    SwPowerCap   |=====================           |
    3819.356     1290     987.1       53    SwPowerCap   |=====================           |
    3870.251     1297     989.1       53    SwPowerCap   |=====================           |
    3921.366     1297     989.1       53    SwPowerCap   |=====================           |
    3971.667     1342     988.1       53    SwPowerCap   |======================          |
    4022.788     1342     988.1       53    SwPowerCap   |======================          |
Average Runtime: 815.434 us
Average Throughput: 1348.38 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 70: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 78: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
Window: 4119.934 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4023 J (avg 976.6 W over window)
SM Clock: avg 1352.4 MHz sd 113.2 MHz min 1155 MHz max 1965 MHz
Power: avg 890.7 W min 252.202 W max 1013.38 W
Temp: avg 60.4 C min 46 C max 62 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.152     1965     252.2       46          none   |================================|
      51.277     1965     252.2       46          none   |================================|
     102.181     1447     336.0       55    SwPowerCap   |========================        |
     153.067     1447     336.0       55    SwPowerCap   |========================        |
     203.972     1447     407.3       57    SwPowerCap   |========================        |
     254.856     1447     407.3       57    SwPowerCap   |========================        |
     305.692     1342     497.9       57    SwPowerCap   |======================          |
     356.533     1342     497.9       57    SwPowerCap   |======================          |
     407.327     1372     575.9       58    SwPowerCap   |======================          |
     458.243     1372     575.9       58    SwPowerCap   |======================          |
     509.163     1440     657.8       60    SwPowerCap   |=======================         |
     559.938     1440     657.8       60    SwPowerCap   |=======================         |
     610.039     1282     731.1       60    SwPowerCap   |=====================           |
     660.797     1282     731.1       60    SwPowerCap   |=====================           |
     711.740     1155     780.0       58    SwPowerCap   |===================             |
     762.467     1155     780.0       58    SwPowerCap   |===================             |
     813.357     1335     869.6       60    SwPowerCap   |======================          |
     864.056     1335     869.6       60    SwPowerCap   |======================          |
     915.029     1290     940.0       60    SwPowerCap   |=====================           |
     965.799     1290     940.0       60    SwPowerCap   |=====================           |
    1016.810     1342    1013.4       60    SwPowerCap   |======================          |
    1067.542     1342    1013.4       60    SwPowerCap   |======================          |
    1118.465     1425    1007.1       60    SwPowerCap   |=======================         |
    1169.325     1425    1007.1       60    SwPowerCap   |=======================         |
    1220.226     1410    1003.8       61    SwPowerCap   |=======================         |
    1271.079     1410    1003.8       61    SwPowerCap   |=======================         |
    1321.966     1327     994.0       61    SwPowerCap   |======================          |
    1372.749     1327     994.0       61    SwPowerCap   |======================          |
    1423.686     1252     987.4       61    SwPowerCap   |====================            |
    1474.558     1252     987.4       61    SwPowerCap   |====================            |
    1525.502     1275     977.6       60    SwPowerCap   |=====================           |
    1576.454     1275     977.6       60    SwPowerCap   |=====================           |
    1627.347     1395     975.3       61    SwPowerCap   |=======================         |
    1678.267     1395     975.3       61    SwPowerCap   |=======================         |
    1729.091     1252     991.3       62    SwPowerCap   |====================            |
    1779.963     1252     991.3       62    SwPowerCap   |====================            |
    1830.773     1395     987.8       61    SwPowerCap   |=======================         |
    1881.708     1395     987.8       61    SwPowerCap   |=======================         |
    1932.602     1372     990.5       62    SwPowerCap   |======================          |
    1983.503     1372     990.5       62    SwPowerCap   |======================          |
    2034.441     1350     990.2       61    SwPowerCap   |======================          |
    2085.393     1350     990.2       61    SwPowerCap   |======================          |
    2136.299     1372     988.9       61    SwPowerCap   |======================          |
    2187.274     1372     988.9       61    SwPowerCap   |======================          |
    2238.174     1290     984.2       62    SwPowerCap   |=====================           |
    2289.030     1290     984.2       62    SwPowerCap   |=====================           |
    2339.957     1335     982.7       61    SwPowerCap   |======================          |
    2390.723     1335     982.7       61    SwPowerCap   |======================          |
    2441.621     1327     985.1       61    SwPowerCap   |======================          |
    2492.490     1327     985.1       61    SwPowerCap   |======================          |
    2543.410     1335     990.9       61    SwPowerCap   |======================          |
    2593.442     1335     990.9       61    SwPowerCap   |======================          |
    2644.348     1305     986.1       61    SwPowerCap   |=====================           |
    2695.235     1342     986.1       61    SwPowerCap   |======================          |
    2746.021     1342     975.3       62    SwPowerCap   |======================          |
    2796.892     1365     975.3       62    SwPowerCap   |======================          |
    2847.655     1365     978.5       62    SwPowerCap   |======================          |
    2898.520     1380     974.6       62    SwPowerCap   |======================          |
    2950.328     1380     974.6       62    SwPowerCap   |======================          |
    3001.224     1305     975.9       62    SwPowerCap   |=====================           |
    3052.101     1305     975.9       62    SwPowerCap   |=====================           |
    3102.963     1342     976.1       62    SwPowerCap   |======================          |
    3153.851     1342     976.1       62    SwPowerCap   |======================          |
    3204.705     1327     972.8       62    SwPowerCap   |======================          |
    3255.599     1327     972.8       62    SwPowerCap   |======================          |
    3306.436     1342     974.8       62    SwPowerCap   |======================          |
    3357.293     1342     974.8       62    SwPowerCap   |======================          |
    3408.108     1335     974.3       62    SwPowerCap   |======================          |
    3458.962     1335     974.3       62    SwPowerCap   |======================          |
    3509.787     1290     973.0       62    SwPowerCap   |=====================           |
    3560.661     1290     973.0       62    SwPowerCap   |=====================           |
    3611.664     1290     976.5       62    SwPowerCap   |=====================           |
    3662.508     1290     976.5       62    SwPowerCap   |=====================           |
    3713.327     1290     981.9       62    SwPowerCap   |=====================           |
    3764.143     1290     981.9       62    SwPowerCap   |=====================           |
    3815.017     1290     981.7       62    SwPowerCap   |=====================           |
    3865.769     1290     981.7       62    SwPowerCap   |=====================           |
    3916.654     1305     981.5       62    SwPowerCap   |=====================           |
    3967.456     1305     981.5       62    SwPowerCap   |=====================           |
    4018.330     1387     981.5       62    SwPowerCap   |=======================         |
    4069.211     1387     981.5       62    SwPowerCap   |=======================         |
Average Runtime: 824.781 us
Average Throughput: 1333.09 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 70: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 78: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
Window: 4016.424 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3935 J (avg 979.7 W over window)
SM Clock: avg 1312.5 MHz sd 122.0 MHz min 1170 MHz max 1965 MHz
Power: avg 883.6 W min 250.783 W max 1000.23 W
Temp: avg 55.0 C min 40 C max 57 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.138     1965     250.8       40          none   |================================|
      51.850     1965     250.8       40          none   |================================|
     102.805     1342     322.7       47    SwPowerCap   |======================          |
     153.796     1342     322.7       47    SwPowerCap   |======================          |
     204.761     1252     402.3       51    SwPowerCap   |====================            |
     255.751     1252     402.3       51    SwPowerCap   |====================            |
     306.734     1237     477.4       51    SwPowerCap   |====================            |
     357.735     1237     477.4       51    SwPowerCap   |====================            |
     408.691     1365     558.4       53    SwPowerCap   |======================          |
     463.738     1365     558.4       53    SwPowerCap   |======================          |
     514.666     1237     629.4       53    SwPowerCap   |====================            |
     565.585     1237     629.4       53    SwPowerCap   |====================            |
     616.512     1215     694.7       52    SwPowerCap   |====================            |
     666.609     1215     694.7       52    SwPowerCap   |====================            |
     717.499     1312     773.9       55    SwPowerCap   |=====================           |
     768.291     1312     773.9       55    SwPowerCap   |=====================           |
     819.150     1237     845.9       54    SwPowerCap   |====================            |
     869.942     1237     845.9       54    SwPowerCap   |====================            |
     920.692     1327     916.4       55    SwPowerCap   |======================          |
     971.488     1327     916.4       55    SwPowerCap   |======================          |
    1022.211     1305     977.6       55    SwPowerCap   |=====================           |
    1073.222     1305     977.6       55    SwPowerCap   |=====================           |
    1123.938     1372    1000.2       55    SwPowerCap   |======================          |
    1175.007     1372    1000.2       55    SwPowerCap   |======================          |
    1225.645     1282     990.6       55    SwPowerCap   |=====================           |
    1276.668     1282     990.6       55    SwPowerCap   |=====================           |
    1327.361     1380     992.3       56    SwPowerCap   |======================          |
    1378.466     1380     992.3       56    SwPowerCap   |======================          |
    1429.175     1170     976.7       55    SwPowerCap   |===================             |
    1480.222     1170     976.7       55    SwPowerCap   |===================             |
    1530.926     1305     967.3       55    SwPowerCap   |=====================           |
    1582.010     1305     967.3       55    SwPowerCap   |=====================           |
    1632.739     1402     976.9       56    SwPowerCap   |=======================         |
    1683.855     1402     976.9       56    SwPowerCap   |=======================         |
    1734.566     1305     978.1       57    SwPowerCap   |=====================           |
    1785.535     1350     978.1       57    SwPowerCap   |======================          |
    1836.228     1350     979.6       56    SwPowerCap   |======================          |
    1887.010     1200     979.6       56    SwPowerCap   |====================            |
    1937.699     1200     986.4       56    SwPowerCap   |====================            |
    1988.643     1312     978.0       56    SwPowerCap   |=====================           |
    2039.301     1312     978.0       56    SwPowerCap   |=====================           |
    2090.333     1252     979.0       56    SwPowerCap   |====================            |
    2141.067     1252     979.0       56    SwPowerCap   |====================            |
    2192.068     1350     974.8       56    SwPowerCap   |======================          |
    2242.792     1350     974.8       56    SwPowerCap   |======================          |
    2292.863     1237     975.2       57    SwPowerCap   |====================            |
    2343.611     1237     975.2       57    SwPowerCap   |====================            |
    2393.688     1380     973.6       57    SwPowerCap   |======================          |
    2444.541     1380     973.6       57    SwPowerCap   |======================          |
    2494.609     1305     993.9       57    SwPowerCap   |=====================           |
    2545.389     1305     993.9       57    SwPowerCap   |=====================           |
    2595.553     1237     990.9       56    SwPowerCap   |====================            |
    2646.415     1237     990.9       56    SwPowerCap   |====================            |
    2696.494     1402     982.7       56    SwPowerCap   |=======================         |
    2747.380     1402     982.7       56    SwPowerCap   |=======================         |
    2798.469     1305     987.3       57    SwPowerCap   |=====================           |
    2849.272     1305     987.3       57    SwPowerCap   |=====================           |
    2900.261     1222     983.7       57    SwPowerCap   |====================            |
    2951.096     1222     983.7       57    SwPowerCap   |====================            |
    3002.080     1335     985.7       56    SwPowerCap   |======================          |
    3052.944     1335     985.7       56    SwPowerCap   |======================          |
    3104.008     1372     984.3       57    SwPowerCap   |======================          |
    3154.819     1372     984.3       57    SwPowerCap   |======================          |
    3204.919     1357     987.4       57    SwPowerCap   |======================          |
    3255.703     1357     987.4       57    SwPowerCap   |======================          |
    3305.799     1305     988.6       57    SwPowerCap   |=====================           |
    3356.649     1305     988.6       57    SwPowerCap   |=====================           |
    3406.832     1237     994.2       57    SwPowerCap   |====================            |
    3457.659     1237     994.2       57    SwPowerCap   |====================            |
    3507.730     1237     989.5       57    SwPowerCap   |====================            |
    3558.559     1237     989.5       57    SwPowerCap   |====================            |
    3609.444     1380     987.2       56    SwPowerCap   |======================          |
    3660.382     1380     987.2       56    SwPowerCap   |======================          |
    3711.344     1237     994.8       57    SwPowerCap   |====================            |
    3762.161     1237     994.8       57    SwPowerCap   |====================            |
    3813.117     1237     982.8       57    SwPowerCap   |====================            |
    3863.927     1237     982.8       57    SwPowerCap   |====================            |
    3914.663     1237     986.1       57    SwPowerCap   |====================            |
    3965.536     1237     986.1       57    SwPowerCap   |====================            |
Average Runtime: 805.665 us
Average Throughput: 1364.73 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 70: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 78: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
Window: 4117.831 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4049 J (avg 983.3 W over window)
SM Clock: avg 1349.5 MHz sd 169.3 MHz min 1170 MHz max 1965 MHz
Power: avg 892.9 W min 266.883 W max 1017.25 W
Temp: avg 56.0 C min 42 C max 59 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.131     1965     266.9       43          none   |================================|
      51.926     1965     272.7       42          none   |================================|
     102.857     1965     272.7       42          none   |================================|
     153.562     1965     366.7       52    SwPowerCap   |================================|
     204.400     1965     366.7       52    SwPowerCap   |================================|
     255.103     1275     442.2       52    SwPowerCap   |=====================           |
     306.004     1275     442.2       52    SwPowerCap   |=====================           |
     356.712     1237     509.6       53    SwPowerCap   |====================            |
     407.702     1237     509.6       53    SwPowerCap   |====================            |
     458.424     1410     575.9       55    SwPowerCap   |=======================         |
     509.339     1410     575.9       55    SwPowerCap   |=======================         |
     559.984     1170     658.6       55    SwPowerCap   |===================             |
     610.936     1170     658.6       55    SwPowerCap   |===================             |
     661.634     1357     732.6       55    SwPowerCap   |======================          |
     712.575     1305     732.6       55    SwPowerCap   |=====================           |
     763.247     1305     801.1       55    SwPowerCap   |=====================           |
     814.250     1372     873.4       55    SwPowerCap   |======================          |
     864.926     1372     873.4       55    SwPowerCap   |======================          |
     915.933     1372     955.9       56    SwPowerCap   |======================          |
     966.636     1372     955.9       56    SwPowerCap   |======================          |
    1016.689     1305    1017.2       55    SwPowerCap   |=====================           |
    1068.391     1305    1017.2       55    SwPowerCap   |=====================           |
    1119.257     1297     995.2       56    SwPowerCap   |=====================           |
    1170.009     1297     995.2       56    SwPowerCap   |=====================           |
    1220.818     1267     993.3       56    SwPowerCap   |=====================           |
    1271.549     1267     993.3       56    SwPowerCap   |=====================           |
    1322.351     1342     991.9       56    SwPowerCap   |======================          |
    1373.163     1342     991.9       56    SwPowerCap   |======================          |
    1423.979     1402     993.4       57    SwPowerCap   |=======================         |
    1474.801     1402     993.4       57    SwPowerCap   |=======================         |
    1525.555     1410     991.2       56    SwPowerCap   |=======================         |
    1576.387     1410     991.2       56    SwPowerCap   |=======================         |
    1627.206     1342     996.5       58    SwPowerCap   |======================          |
    1677.997     1342     996.5       58    SwPowerCap   |======================          |
    1728.810     1305     996.9       57    SwPowerCap   |=====================           |
    1779.655     1305     996.9       57    SwPowerCap   |=====================           |
    1830.503     1432    1000.7       57    SwPowerCap   |=======================         |
    1881.369     1432    1000.7       57    SwPowerCap   |=======================         |
    1932.237     1342     997.3       58    SwPowerCap   |======================          |
    1983.150     1342     997.3       58    SwPowerCap   |======================          |
    2034.000     1327    1000.1       57    SwPowerCap   |======================          |
    2084.798     1327    1000.1       57    SwPowerCap   |======================          |
    2135.657     1305    1001.3       57    SwPowerCap   |=====================           |
    2186.394     1305    1001.3       57    SwPowerCap   |=====================           |
    2237.232     1245    1003.3       57    SwPowerCap   |====================            |
    2288.075     1245    1003.3       57    SwPowerCap   |====================            |
    2338.922     1252    1004.5       57    SwPowerCap   |====================            |
    2389.812     1252    1004.5       57    SwPowerCap   |====================            |
    2440.641     1320     995.6       57    SwPowerCap   |=====================           |
    2491.520     1320     995.6       57    SwPowerCap   |=====================           |
    2542.291     1342    1001.3       58    SwPowerCap   |======================          |
    2593.124     1342    1001.3       58    SwPowerCap   |======================          |
    2643.857     1170     996.4       57    SwPowerCap   |===================             |
    2694.679     1170     996.4       57    SwPowerCap   |===================             |
    2745.383     1395     998.2       57    SwPowerCap   |=======================         |
    2796.245     1395     998.2       57    SwPowerCap   |=======================         |
    2847.049     1237     994.0       57    SwPowerCap   |====================            |
    2897.856     1237     994.0       57    SwPowerCap   |====================            |
    2948.658     1327     986.3       57    SwPowerCap   |======================          |
    2999.637     1327     986.3       57    SwPowerCap   |======================          |
    3050.417     1260     985.3       58    SwPowerCap   |=====================           |
    3101.283     1260     985.3       58    SwPowerCap   |=====================           |
    3152.322     1305     983.0       57    SwPowerCap   |=====================           |
    3203.074     1305     983.0       57    SwPowerCap   |=====================           |
    3253.921     1305     982.3       57    SwPowerCap   |=====================           |
    3304.706     1305     982.3       57    SwPowerCap   |=====================           |
    3355.556     1237     981.7       58    SwPowerCap   |====================            |
    3406.408     1237     981.7       58    SwPowerCap   |====================            |
    3457.171     1305     983.7       57    SwPowerCap   |=====================           |
    3508.051     1305     983.7       57    SwPowerCap   |=====================           |
    3558.752     1327     979.9       58    SwPowerCap   |======================          |
    3609.628     1327     979.9       58    SwPowerCap   |======================          |
    3660.307     1245     978.8       57    SwPowerCap   |====================            |
    3711.171     1245     978.8       57    SwPowerCap   |====================            |
    3761.848     1380     975.5       58    SwPowerCap   |======================          |
    3812.812     1380     975.5       58    SwPowerCap   |======================          |
    3863.476     1170     974.3       59    SwPowerCap   |===================             |
    3914.435     1305     974.3       59    SwPowerCap   |=====================           |
    3965.106     1305     974.1       58    SwPowerCap   |=====================           |
    4016.134     1305     974.1       58    SwPowerCap   |=====================           |
    4066.830     1305     971.6       58    SwPowerCap   |=====================           |
Average Runtime: 829.213 us
Average Throughput: 1325.97 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 70: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 78: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
Window: 4021.682 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3910 J (avg 972.3 W over window)
SM Clock: avg 1376.5 MHz sd 106.1 MHz min 1237 MHz max 1965 MHz
Power: avg 885.5 W min 258.428 W max 997.785 W
Temp: avg 54.2 C min 40 C max 57 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.278     1965     258.4       40          none   |================================|
      52.174     1965     258.4       40          none   |================================|
     102.984     1440     326.6       40          none   |=======================         |
     153.868     1440     326.6       40          none   |=======================         |
     204.657     1410     408.9       50    SwPowerCap   |=======================         |
     255.604     1410     408.9       50    SwPowerCap   |=======================         |
     306.391     1387     477.5       51    SwPowerCap   |=======================         |
     357.427     1387     477.5       51    SwPowerCap   |=======================         |
     408.257     1365     564.0       52    SwPowerCap   |======================          |
     459.247     1365     564.0       52    SwPowerCap   |======================          |
     510.082     1237     634.5       51    SwPowerCap   |====================            |
     561.108     1237     634.5       51    SwPowerCap   |====================            |
     611.943     1350     699.9       53    SwPowerCap   |======================          |
     662.929     1350     699.9       53    SwPowerCap   |======================          |
     713.764     1342     769.3       53    SwPowerCap   |======================          |
     764.780     1342     769.3       53    SwPowerCap   |======================          |
     815.615     1312     830.5       53    SwPowerCap   |=====================           |
     866.619     1312     830.5       53    SwPowerCap   |=====================           |
     917.464     1387     914.0       53    SwPowerCap   |=======================         |
     968.440     1387     914.0       53    SwPowerCap   |=======================         |
    1019.288     1372     984.5       54    SwPowerCap   |======================          |
    1070.322     1372     984.5       54    SwPowerCap   |======================          |
    1121.110     1372     991.6       54    SwPowerCap   |======================          |
    1171.985     1372     991.6       54    SwPowerCap   |======================          |
    1222.807     1417     983.0       54    SwPowerCap   |=======================         |
    1273.748     1417     983.0       54    SwPowerCap   |=======================         |
    1324.539     1380     980.1       55    SwPowerCap   |======================          |
    1375.519     1380     980.1       55    SwPowerCap   |======================          |
    1426.304     1410     971.1       55    SwPowerCap   |=======================         |
    1477.264     1410     971.1       55    SwPowerCap   |=======================         |
    1528.077     1297     974.2       55    SwPowerCap   |=====================           |
    1579.063     1297     974.2       55    SwPowerCap   |=====================           |
    1629.894     1425     983.4       55    SwPowerCap   |=======================         |
    1680.924     1425     983.4       55    SwPowerCap   |=======================         |
    1731.752     1327     983.6       55    SwPowerCap   |======================          |
    1782.784     1327     983.6       55    SwPowerCap   |======================          |
    1833.608     1425     983.2       55    SwPowerCap   |=======================         |
    1884.542     1425     983.2       55    SwPowerCap   |=======================         |
    1935.363     1455     985.0       57    SwPowerCap   |========================        |
    1986.258     1305     985.0       57    SwPowerCap   |=====================           |
    2037.084     1305     988.0       57    SwPowerCap   |=====================           |
    2087.980     1372     984.8       57    SwPowerCap   |======================          |
    2138.795     1372     984.8       55    SwPowerCap   |======================          |
    2189.644     1312     984.7       55    SwPowerCap   |=====================           |
    2240.478     1312     984.7       55    SwPowerCap   |=====================           |
    2291.415     1440     982.8       57    SwPowerCap   |=======================         |
    2342.256     1440     982.8       57    SwPowerCap   |=======================         |
    2393.249     1305     985.5       56    SwPowerCap   |=====================           |
    2444.074     1305     985.5       56    SwPowerCap   |=====================           |
    2495.056     1305     985.0       56    SwPowerCap   |=====================           |
    2545.897     1305     985.0       56    SwPowerCap   |=====================           |
    2596.849     1350     987.0       56    SwPowerCap   |======================          |
    2647.681     1350     987.0       56    SwPowerCap   |======================          |
    2698.660     1335     984.8       56    SwPowerCap   |======================          |
    2749.445     1335     984.8       56    SwPowerCap   |======================          |
    2800.422     1395     985.3       56    SwPowerCap   |=======================         |
    2851.220     1395     985.3       56    SwPowerCap   |=======================         |
    2902.172     1402     988.6       56    SwPowerCap   |=======================         |
    2952.979     1402     988.6       56    SwPowerCap   |=======================         |
    3003.956     1305     985.2       56    SwPowerCap   |=====================           |
    3054.920     1305     985.2       56    SwPowerCap   |=====================           |
    3105.846     1357     990.7       56    SwPowerCap   |======================          |
    3156.659     1357     990.7       56    SwPowerCap   |======================          |
    3207.523     1335     990.2       56    SwPowerCap   |======================          |
    3258.308     1335     990.2       56    SwPowerCap   |======================          |
    3309.199     1387     991.0       57    SwPowerCap   |=======================         |
    3360.036     1387     991.0       57    SwPowerCap   |=======================         |
    3410.958     1357     986.4       56    SwPowerCap   |======================          |
    3461.815     1357     986.4       56    SwPowerCap   |======================          |
    3512.614     1432     987.0       57    SwPowerCap   |=======================         |
    3563.603     1432     987.0       57    SwPowerCap   |=======================         |
    3614.414     1350     993.7       56    SwPowerCap   |======================          |
    3665.366     1350     993.7       56    SwPowerCap   |======================          |
    3716.185     1297     996.5       56    SwPowerCap   |=====================           |
    3767.176     1297     996.5       56    SwPowerCap   |=====================           |
    3818.013     1357     997.8       57    SwPowerCap   |======================          |
    3868.988     1357     997.8       57    SwPowerCap   |======================          |
    3919.819     1327     992.0       56    SwPowerCap   |======================          |
    3970.821     1327     992.0       56    SwPowerCap   |======================          |
Average Runtime: 804.28 us
Average Throughput: 1367.08 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 74 / 74, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 4096 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3867.672 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3783 J (avg 978.2 W over window)
SM Clock: avg 1267.5 MHz sd 143.8 MHz min 1200 MHz max 1965 MHz
Power: avg 885.9 W min 248.554 W max 1012.75 W
Temp: avg 49.0 C min 33 C max 52 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.130     1965     248.8       34          none   |================================|
      51.885     1965     248.6       33          none   |================================|
     102.873     1965     248.6       33          none   |================================|
     153.681     1305     334.5       42    SwPowerCap   |=====================           |
     204.631     1305     334.5       42    SwPowerCap   |=====================           |
     255.466     1297     411.4       44    SwPowerCap   |=====================           |
     306.459     1305     411.4       44    SwPowerCap   |=====================           |
     357.312     1305     474.5       45    SwPowerCap   |=====================           |
     408.383     1305     569.1       46    SwPowerCap   |=====================           |
     459.220     1305     569.1       46    SwPowerCap   |=====================           |
     510.292     1305     645.1       47    SwPowerCap   |=====================           |
     561.113     1305     645.1       47    SwPowerCap   |=====================           |
     612.170     1207     715.9       47    SwPowerCap   |====================            |
     663.004     1207     715.9       47    SwPowerCap   |====================            |
     713.153     1200     791.8       48    SwPowerCap   |====================            |
     763.993     1200     791.8       48    SwPowerCap   |====================            |
     814.996     1207     851.5       48    SwPowerCap   |====================            |
     865.840     1207     851.5       48    SwPowerCap   |====================            |
     916.860     1237     938.3       48    SwPowerCap   |====================            |
     967.700     1237     938.3       48    SwPowerCap   |====================            |
    1018.709     1237    1012.8       49    SwPowerCap   |====================            |
    1069.540     1237    1012.8       49    SwPowerCap   |====================            |
    1120.453     1237    1002.8       49    SwPowerCap   |====================            |
    1171.280     1237    1002.8       49    SwPowerCap   |====================            |
    1222.238     1237    1001.7       49    SwPowerCap   |====================            |
    1273.081     1237    1001.7       49    SwPowerCap   |====================            |
    1324.001     1237     996.2       49    SwPowerCap   |====================            |
    1374.893     1237     996.2       49    SwPowerCap   |====================            |
    1425.845     1237     993.5       50    SwPowerCap   |====================            |
    1476.784     1237     993.5       50    SwPowerCap   |====================            |
    1527.603     1237     990.0       50    SwPowerCap   |====================            |
    1578.620     1237     990.0       50    SwPowerCap   |====================            |
    1629.463     1237     992.1       50    SwPowerCap   |====================            |
    1680.523     1237     992.1       50    SwPowerCap   |====================            |
    1731.474     1222     992.8       50    SwPowerCap   |====================            |
    1782.520     1222     992.8       50    SwPowerCap   |====================            |
    1833.309     1237     992.4       50    SwPowerCap   |====================            |
    1884.306     1237     992.4       50    SwPowerCap   |====================            |
    1935.159     1230     992.0       50    SwPowerCap   |====================            |
    1986.167     1230     992.0       50    SwPowerCap   |====================            |
    2036.997     1237     991.1       50    SwPowerCap   |====================            |
    2087.920     1237     991.1       50    SwPowerCap   |====================            |
    2138.761     1237     990.0       51    SwPowerCap   |====================            |
    2189.680     1237     990.0       51    SwPowerCap   |====================            |
    2240.523     1230     989.7       51    SwPowerCap   |====================            |
    2291.524     1230     989.7       51    SwPowerCap   |====================            |
    2342.365     1230     990.4       51    SwPowerCap   |====================            |
    2393.439     1230     990.4       51    SwPowerCap   |====================            |
    2444.283     1230     991.0       51    SwPowerCap   |====================            |
    2495.368     1230     991.0       51    SwPowerCap   |====================            |
    2546.224     1230     991.2       51    SwPowerCap   |====================            |
    2596.267     1230     991.2       51    SwPowerCap   |====================            |
    2647.103     1215     991.3       51    SwPowerCap   |====================            |
    2698.154     1215     991.3       51    SwPowerCap   |====================            |
    2749.109     1230     990.7       51    SwPowerCap   |====================            |
    2800.161     1230     990.7       51    SwPowerCap   |====================            |
    2851.007     1230     990.3       51    SwPowerCap   |====================            |
    2902.076     1230     990.3       51    SwPowerCap   |====================            |
    2952.923     1237     990.5       51    SwPowerCap   |====================            |
    3003.923     1237     990.5       51    SwPowerCap   |====================            |
    3054.800     1237     990.8       51    SwPowerCap   |====================            |
    3105.765     1237     990.8       51    SwPowerCap   |====================            |
    3156.610     1237     991.2       52    SwPowerCap   |====================            |
    3207.547     1222     991.2       52    SwPowerCap   |====================            |
    3258.394     1222     990.8       52    SwPowerCap   |====================            |
    3309.419     1237     990.8       52    SwPowerCap   |====================            |
    3360.273     1237     990.5       52    SwPowerCap   |====================            |
    3411.360     1207     990.1       52    SwPowerCap   |====================            |
    3462.195     1207     990.1       52    SwPowerCap   |====================            |
    3513.254     1237     989.7       52    SwPowerCap   |====================            |
    3564.104     1237     989.7       52    SwPowerCap   |====================            |
    3614.149     1237     989.6       52    SwPowerCap   |====================            |
    3664.993     1237     989.6       52    SwPowerCap   |====================            |
    3715.136     1230     989.9       52    SwPowerCap   |====================            |
    3765.980     1230     989.9       52    SwPowerCap   |====================            |
    3817.041     1237     990.0       52    SwPowerCap   |====================            |
Average Runtime: 769.677 us
Average Throughput: 1428.54 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 76 / 72, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 76: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
cuBLASLt M 4096 SMs 72: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 3971.869 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3912 J (avg 985.1 W over window)
SM Clock: avg 1367.2 MHz sd 100.7 MHz min 1305 MHz max 1965 MHz
Power: avg 889.8 W min 247.708 W max 1013.67 W
Temp: avg 46.6 C min 32 C max 49 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.282     1965     247.7       32          none   |================================|
      53.854     1965     247.7       32          none   |================================|
     104.823     1395     336.2       38          none   |=======================         |
     155.665     1395     336.2       38          none   |=======================         |
     206.599     1395     413.8       41    SwPowerCap   |=======================         |
     257.507     1395     413.8       41    SwPowerCap   |=======================         |
     308.414     1395     487.6       43    SwPowerCap   |=======================         |
     359.435     1395     487.6       43    SwPowerCap   |=======================         |
     410.288     1395     572.6       44    SwPowerCap   |=======================         |
     461.225     1395     572.6       44    SwPowerCap   |=======================         |
     512.085     1342     645.5       45    SwPowerCap   |======================          |
     562.947     1342     645.5       45    SwPowerCap   |======================          |
     613.798     1305     717.5       45    SwPowerCap   |=====================           |
     664.660     1305     717.5       45    SwPowerCap   |=====================           |
     715.587     1380     792.6       45    SwPowerCap   |======================          |
     766.394     1380     792.6       45    SwPowerCap   |======================          |
     817.319     1327     865.1       46    SwPowerCap   |======================          |
     868.187     1327     865.1       46    SwPowerCap   |======================          |
     919.073     1380     942.6       46    SwPowerCap   |======================          |
     969.972     1380     942.6       46    SwPowerCap   |======================          |
    1020.922     1327    1013.7       47    SwPowerCap   |======================          |
    1071.848     1327    1013.7       47    SwPowerCap   |======================          |
    1122.745     1342     999.1       47    SwPowerCap   |======================          |
    1173.645     1342     999.1       47    SwPowerCap   |======================          |
    1224.595     1327     997.3       47    SwPowerCap   |======================          |
    1275.511     1327     997.3       47    SwPowerCap   |======================          |
    1326.404     1372     991.3       47    SwPowerCap   |======================          |
    1377.327     1372     991.3       47    SwPowerCap   |======================          |
    1428.199     1372     985.5       47    SwPowerCap   |======================          |
    1479.072     1372     985.5       47    SwPowerCap   |======================          |
    1530.011     1365     982.2       47    SwPowerCap   |======================          |
    1580.937     1365     982.2       47    SwPowerCap   |======================          |
    1631.849     1327     984.6       47    SwPowerCap   |======================          |
    1682.692     1327     984.6       47    SwPowerCap   |======================          |
    1733.562     1342     984.9       47    SwPowerCap   |======================          |
    1784.346     1342     984.9       47    SwPowerCap   |======================          |
    1835.236     1342     984.9       48    SwPowerCap   |======================          |
    1886.078     1342     984.9       48    SwPowerCap   |======================          |
    1936.935     1342     983.0       48    SwPowerCap   |======================          |
    1987.825     1342     983.0       48    SwPowerCap   |======================          |
    2038.774     1372     983.4       48    SwPowerCap   |======================          |
    2089.722     1372     983.4       48    SwPowerCap   |======================          |
    2140.644     1327     983.3       48    SwPowerCap   |======================          |
    2191.563     1327     983.3       48    SwPowerCap   |======================          |
    2242.437     1327     983.2       48    SwPowerCap   |======================          |
    2293.364     1327     983.2       48    SwPowerCap   |======================          |
    2344.274     1327     984.9       48    SwPowerCap   |======================          |
    2395.163     1327     984.9       48    SwPowerCap   |======================          |
    2445.987     1342     985.8       48    SwPowerCap   |======================          |
    2496.998     1342     985.8       48    SwPowerCap   |======================          |
    2547.752     1342     986.8       48    SwPowerCap   |======================          |
    2598.617     1342     986.8       48    SwPowerCap   |======================          |
    2649.436     1387     987.8       48    SwPowerCap   |=======================         |
    2700.245     1387     987.8       48    SwPowerCap   |=======================         |
    2751.049     1395     988.4       48    SwPowerCap   |=======================         |
    2801.836     1395     988.4       48    SwPowerCap   |=======================         |
    2852.560     1350     988.5       49    SwPowerCap   |======================          |
    2903.440     1342     988.5       49    SwPowerCap   |======================          |
    2954.173     1342     987.4       49    SwPowerCap   |======================          |
    3005.220     1327     987.4       49    SwPowerCap   |======================          |
    3055.945     1327     989.4       48    SwPowerCap   |======================          |
    3106.944     1305     989.9       48    SwPowerCap   |=====================           |
    3157.684     1305     989.9       48    SwPowerCap   |=====================           |
    3208.702     1342     988.9       48    SwPowerCap   |======================          |
    3259.438     1342     988.9       48    SwPowerCap   |======================          |
    3310.523     1335     989.3       49    SwPowerCap   |======================          |
    3361.306     1335     989.3       49    SwPowerCap   |======================          |
    3412.328     1327     990.3       49    SwPowerCap   |======================          |
    3463.077     1327     990.3       49    SwPowerCap   |======================          |
    3514.015     1305     991.1       49    SwPowerCap   |=====================           |
    3564.784     1305     991.1       49    SwPowerCap   |=====================           |
    3615.771     1365     992.5       49    SwPowerCap   |======================          |
    3666.528     1365     992.5       49    SwPowerCap   |======================          |
    3717.580     1372     991.6       49    SwPowerCap   |======================          |
    3768.364     1372     991.6       49    SwPowerCap   |======================          |
    3819.349     1380     991.8       49    SwPowerCap   |======================          |
    3870.089     1380     991.8       49    SwPowerCap   |======================          |
    3921.131     1380     993.1       49    SwPowerCap   |======================          |
Average Runtime: 793.698 us
Average Throughput: 1385.3 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 70: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 78: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
Window: 4083.376 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4008 J (avg 981.5 W over window)
SM Clock: avg 1312.2 MHz sd 165.1 MHz min 1110 MHz max 1965 MHz
Power: avg 881.1 W min 248.142 W max 1002.44 W
Temp: avg 44.6 C min 30 C max 47 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.157     1965     248.1       30          none   |================================|
      51.244     1965     248.1       30          none   |================================|
     101.981     1965     284.9       30          none   |================================|
     152.833     1965     284.9       30          none   |================================|
     203.512     1237     381.2       41    SwPowerCap   |====================            |
     254.416     1237     381.2       41    SwPowerCap   |====================            |
     305.105     1350     460.2       41    SwPowerCap   |======================          |
     356.048     1350     460.2       41    SwPowerCap   |======================          |
     406.675     1305     531.0       42    SwPowerCap   |=====================           |
     457.638     1305     531.0       42    SwPowerCap   |=====================           |
     508.384     1237     608.1       42    SwPowerCap   |====================            |
     561.447     1110     676.4       42    SwPowerCap   |==================              |
     619.159     1110     676.4       43    SwPowerCap   |==================              |
     676.286     1320     747.1       43    SwPowerCap   |=====================           |
     728.044     1320     747.1       43    SwPowerCap   |=====================           |
     779.041     1185     819.5       44    SwPowerCap   |===================             |
     829.742     1185     819.5       44    SwPowerCap   |===================             |
     880.670     1357     889.6       44    SwPowerCap   |======================          |
     931.395     1357     889.6       44    SwPowerCap   |======================          |
     982.154     1305     965.5       45    SwPowerCap   |=====================           |
    1032.918     1305     965.5       45    SwPowerCap   |=====================           |
    1083.751     1200    1002.4       45    SwPowerCap   |====================            |
    1134.492     1200    1002.4       45    SwPowerCap   |====================            |
    1185.423     1305     986.7       45    SwPowerCap   |=====================           |
    1236.170     1305     986.7       45    SwPowerCap   |=====================           |
    1287.171     1237     980.7       45    SwPowerCap   |====================            |
    1337.892     1237     980.7       45    SwPowerCap   |====================            |
    1388.895     1342     979.9       45    SwPowerCap   |======================          |
    1439.589     1342     979.9       45    SwPowerCap   |======================          |
    1490.620     1327     980.3       46    SwPowerCap   |======================          |
    1541.317     1327     980.3       46    SwPowerCap   |======================          |
    1592.261     1237     979.6       46    SwPowerCap   |====================            |
    1642.911     1237     979.6       46    SwPowerCap   |====================            |
    1693.849     1365     983.2       46    SwPowerCap   |======================          |
    1744.603     1365     983.2       46    SwPowerCap   |======================          |
    1795.531     1170     985.2       46    SwPowerCap   |===================             |
    1846.135     1170     985.2       46    SwPowerCap   |===================             |
    1897.021     1350     986.4       45    SwPowerCap   |======================          |
    1947.714     1350     986.4       45    SwPowerCap   |======================          |
    1998.428     1222     978.6       45    SwPowerCap   |====================            |
    2049.084     1222     978.6       45    SwPowerCap   |====================            |
    2099.842     1417     981.7       46    SwPowerCap   |=======================         |
    2150.569     1417     981.7       46    SwPowerCap   |=======================         |
    2201.413     1237     975.2       46    SwPowerCap   |====================            |
    2252.078     1237     975.2       46    SwPowerCap   |====================            |
    2302.972     1342     978.9       47    SwPowerCap   |======================          |
    2353.645     1342     978.9       47    SwPowerCap   |======================          |
    2404.620     1200     976.4       46    SwPowerCap   |====================            |
    2455.300     1200     976.4       46    SwPowerCap   |====================            |
    2506.250     1237     976.9       47    SwPowerCap   |====================            |
    2556.904     1237     976.9       47    SwPowerCap   |====================            |
    2608.695     1380     977.8       46    SwPowerCap   |======================          |
    2660.457     1380     977.8       46    SwPowerCap   |======================          |
    2711.245     1237     978.4       47    SwPowerCap   |====================            |
    2762.018     1200     978.4       47    SwPowerCap   |====================            |
    2812.817     1200     974.1       46    SwPowerCap   |====================            |
    2863.612     1237     976.0       46    SwPowerCap   |====================            |
    2914.361     1237     976.0       47    SwPowerCap   |====================            |
    2965.161     1387     980.2       46    SwPowerCap   |=======================         |
    3015.872     1387     980.2       46    SwPowerCap   |=======================         |
    3066.578     1237     979.0       47    SwPowerCap   |====================            |
    3117.326     1237     979.0       47    SwPowerCap   |====================            |
    3168.152     1237     981.6       46    SwPowerCap   |====================            |
    3218.916     1237     981.6       46    SwPowerCap   |====================            |
    3269.721     1177     982.1       46    SwPowerCap   |===================             |
    3320.368     1177     982.1       46    SwPowerCap   |===================             |
    3371.206     1252     982.7       46    SwPowerCap   |====================            |
    3421.911     1252     982.7       46    SwPowerCap   |====================            |
    3472.875     1282     977.8       46    SwPowerCap   |=====================           |
    3523.537     1282     977.8       46    SwPowerCap   |=====================           |
    3574.459     1372     977.0       47    SwPowerCap   |======================          |
    3625.134     1372     977.0       47    SwPowerCap   |======================          |
    3676.023     1245     978.7       47    SwPowerCap   |====================            |
    3726.707     1245     978.7       47    SwPowerCap   |====================            |
    3777.618     1305     981.3       47    SwPowerCap   |=====================           |
    3828.302     1305     981.3       47    SwPowerCap   |=====================           |
    3879.213     1305     981.0       47    SwPowerCap   |=====================           |
    3930.842     1305     981.0       47    SwPowerCap   |=====================           |
    3981.677     1350     985.8       47    SwPowerCap   |======================          |
    4032.391     1350     985.8       47    SwPowerCap   |======================          |
Average Runtime: 814.362 us
Average Throughput: 1350.15 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 74 / 74, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 4096 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3928.908 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3904 J (avg 993.8 W over window)
SM Clock: avg 1328.0 MHz sd 134.5 MHz min 1245 MHz max 1965 MHz
Power: avg 887.6 W min 250.167 W max 1009.82 W
Temp: avg 50.8 C min 35 C max 53 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.344     1965     250.2       35          none   |================================|
      52.156     1965     284.3       35          none   |================================|
     102.896     1965     284.3       40          none   |================================|
     153.525     1320     380.9       45    SwPowerCap   |=====================           |
     204.012     1320     380.9       45    SwPowerCap   |=====================           |
     254.131     1357     448.2       46    SwPowerCap   |======================          |
     305.440     1357     448.2       46    SwPowerCap   |======================          |
     356.269     1365     522.6       48    SwPowerCap   |======================          |
     406.835     1365     522.6       48    SwPowerCap   |======================          |
     457.049     1350     615.0       49    SwPowerCap   |======================          |
     508.144     1350     615.0       49    SwPowerCap   |======================          |
     558.318     1335     676.6       49    SwPowerCap   |======================          |
     608.949     1335     676.6       49    SwPowerCap   |======================          |
     659.465     1327     758.9       49    SwPowerCap   |======================          |
     710.171     1327     758.9       49    SwPowerCap   |======================          |
     760.517     1245     820.9       50    SwPowerCap   |====================            |
     811.394     1245     820.9       50    SwPowerCap   |====================            |
     873.313     1357     895.2       50    SwPowerCap   |======================          |
     924.207     1357     895.2       50    SwPowerCap   |======================          |
     974.555     1275     968.8       51    SwPowerCap   |=====================           |
    1024.906     1275     968.8       51    SwPowerCap   |=====================           |
    1075.119     1297    1009.8       51    SwPowerCap   |=====================           |
    1125.559     1297    1009.8       51    SwPowerCap   |=====================           |
    1175.954     1305    1001.2       51    SwPowerCap   |=====================           |
    1227.107     1305    1001.2       51    SwPowerCap   |=====================           |
    1277.534     1290     997.0       51    SwPowerCap   |=====================           |
    1328.634     1290     997.0       51    SwPowerCap   |=====================           |
    1378.915     1290     992.4       51    SwPowerCap   |=====================           |
    1429.859     1290     992.4       51    SwPowerCap   |=====================           |
    1491.216     1290     987.6       51    SwPowerCap   |=====================           |
    1541.880     1290     987.6       51    SwPowerCap   |=====================           |
    1597.642     1275     988.3       51    SwPowerCap   |=====================           |
    1649.695     1275     988.3       51    SwPowerCap   |=====================           |
    1701.730     1275     991.7       52    SwPowerCap   |=====================           |
    1752.468     1350     991.7       52    SwPowerCap   |======================          |
    1803.361     1350     992.2       52    SwPowerCap   |======================          |
    1853.570     1245     990.8       52    SwPowerCap   |====================            |
    1903.769     1245     990.8       52    SwPowerCap   |====================            |
    1954.690     1297     986.4       52    SwPowerCap   |=====================           |
    2005.632     1297     986.4       52    SwPowerCap   |=====================           |
    2056.698     1245     986.4       52    SwPowerCap   |====================            |
    2107.596     1245     986.4       52    SwPowerCap   |====================            |
    2158.351     1290     986.0       52    SwPowerCap   |=====================           |
    2208.747     1290     986.0       52    SwPowerCap   |=====================           |
    2259.140     1297     987.0       52    SwPowerCap   |=====================           |
    2310.129     1297     987.0       52    SwPowerCap   |=====================           |
    2361.083     1245     988.8       53    SwPowerCap   |====================            |
    2411.441     1245     988.8       53    SwPowerCap   |====================            |
    2461.851     1365     988.7       53    SwPowerCap   |======================          |
    2512.939     1365     988.7       53    SwPowerCap   |======================          |
    2563.179     1297     989.3       53    SwPowerCap   |=====================           |
    2613.611     1297     989.3       53    SwPowerCap   |=====================           |
    2663.780     1290     988.7       53    SwPowerCap   |=====================           |
    2714.778     1290     988.7       53    SwPowerCap   |=====================           |
    2765.410     1245     986.5       53    SwPowerCap   |====================            |
    2816.165     1245     986.5       53    SwPowerCap   |====================            |
    2866.543     1372     983.9       52    SwPowerCap   |======================          |
    2917.566     1372     983.9       52    SwPowerCap   |======================          |
    2967.953     1260     989.3       53    SwPowerCap   |=====================           |
    3018.768     1260     989.3       53    SwPowerCap   |=====================           |
    3068.866     1320     988.4       53    SwPowerCap   |=====================           |
    3119.391     1320     988.4       53    SwPowerCap   |=====================           |
    3169.882     1260     991.1       53    SwPowerCap   |=====================           |
    3220.723     1260     991.1       53    SwPowerCap   |=====================           |
    3270.999     1335     990.1       53    SwPowerCap   |======================          |
    3321.665     1335     990.1       53    SwPowerCap   |======================          |
    3421.660     1290     990.0       53    SwPowerCap   |=====================           |
    3472.049     1260     989.8       53    SwPowerCap   |=====================           |
    3523.039     1260     989.8       53    SwPowerCap   |=====================           |
    3573.484     1312     987.5       53    SwPowerCap   |=====================           |
    3624.541     1312     987.5       53    SwPowerCap   |=====================           |
    3675.721     1320     987.5       53    SwPowerCap   |=====================           |
    3726.431     1320     987.5       53    SwPowerCap   |=====================           |
    3776.770     1275     990.1       53    SwPowerCap   |=====================           |
    3827.493     1275     990.1       53    SwPowerCap   |=====================           |
    3878.548     1350     992.9       53    SwPowerCap   |======================          |
Average Runtime: 783.388 us
Average Throughput: 1403.53 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 70: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 78: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
Window: 4080.945 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4021 J (avg 985.3 W over window)
SM Clock: avg 1382.4 MHz sd 120.8 MHz min 1290 MHz max 1965 MHz
Power: avg 882.4 W min 245.723 W max 1009.32 W
Temp: avg 46.2 C min 32 C max 48 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.131     1965     245.7       32          none   |================================|
      51.187     1965     258.1       32          none   |================================|
     102.018     1965     258.1       32          none   |================================|
     152.773     1365     346.1       41    SwPowerCap   |======================          |
     203.545     1365     346.1       41    SwPowerCap   |======================          |
     254.312     1365     419.0       42    SwPowerCap   |======================          |
     304.998     1365     419.0       42    SwPowerCap   |======================          |
     356.835     1440     501.4       45    SwPowerCap   |=======================         |
     407.649     1440     501.4       45    SwPowerCap   |=======================         |
     458.470     1425     572.2       45    SwPowerCap   |=======================         |
     509.297     1425     572.2       45    SwPowerCap   |=======================         |
     560.116     1410     654.6       45    SwPowerCap   |=======================         |
     610.960     1410     654.6       45    SwPowerCap   |=======================         |
     661.766     1357     716.4       45    SwPowerCap   |======================          |
     712.647     1357     716.4       45    SwPowerCap   |======================          |
     763.465     1402     798.9       46    SwPowerCap   |=======================         |
     814.288     1402     798.9       46    SwPowerCap   |=======================         |
     865.127     1365     871.1       45    SwPowerCap   |======================          |
     915.972     1365     871.1       45    SwPowerCap   |======================          |
     966.835     1305     947.0       46    SwPowerCap   |=====================           |
    1017.729     1305     947.0       46    SwPowerCap   |=====================           |
    1068.561     1410    1009.3       47    SwPowerCap   |=======================         |
    1119.481     1410    1009.3       47    SwPowerCap   |=======================         |
    1170.273     1305    1004.0       47    SwPowerCap   |=====================           |
    1221.099     1372    1004.0       47    SwPowerCap   |======================          |
    1271.876     1372     998.9       47    SwPowerCap   |======================          |
    1322.660     1395     998.9       47    SwPowerCap   |=======================         |
    1373.541     1395     991.9       47    SwPowerCap   |=======================         |
    1424.328     1410     987.0       47    SwPowerCap   |=======================         |
    1475.147     1410     987.0       47    SwPowerCap   |=======================         |
    1526.046     1305     983.6       47    SwPowerCap   |=====================           |
    1576.869     1305     983.6       47    SwPowerCap   |=====================           |
    1629.667     1305     985.1       47    SwPowerCap   |=====================           |
    1680.503     1305     985.1       47    SwPowerCap   |=====================           |
    1731.423     1305     988.6       47    SwPowerCap   |=====================           |
    1782.287     1305     988.6       47    SwPowerCap   |=====================           |
    1833.148     1372     989.9       47    SwPowerCap   |======================          |
    1884.071     1372     989.9       47    SwPowerCap   |======================          |
    1935.030     1350     986.1       47    SwPowerCap   |======================          |
    1986.977     1350     986.1       47    SwPowerCap   |======================          |
    2037.914     1402     986.5       48    SwPowerCap   |=======================         |
    2088.776     1402     986.5       48    SwPowerCap   |=======================         |
    2139.700     1380     980.9       47    SwPowerCap   |======================          |
    2190.510     1380     980.9       47    SwPowerCap   |======================          |
    2241.418     1372     978.1       47    SwPowerCap   |======================          |
    2292.254     1372     978.1       47    SwPowerCap   |======================          |
    2349.360     1372     982.3       47    SwPowerCap   |======================          |
    2400.138     1372     982.3       47    SwPowerCap   |======================          |
    2451.071     1305     981.7       48    SwPowerCap   |=====================           |
    2501.838     1305     981.7       48    SwPowerCap   |=====================           |
    2552.800     1357     983.8       48    SwPowerCap   |======================          |
    2603.546     1357     983.8       48    SwPowerCap   |======================          |
    2654.599     1290     981.5       47    SwPowerCap   |=====================           |
    2705.532     1290     981.5       47    SwPowerCap   |=====================           |
    2756.540     1372     980.6       47    SwPowerCap   |======================          |
    2807.302     1372     980.6       47    SwPowerCap   |======================          |
    2858.317     1320     981.9       48    SwPowerCap   |=====================           |
    2909.041     1320     981.9       48    SwPowerCap   |=====================           |
    2960.066     1320     979.2       48    SwPowerCap   |=====================           |
    3010.789     1320     979.2       48    SwPowerCap   |=====================           |
    3061.677     1365     978.4       48    SwPowerCap   |======================          |
    3112.437     1365     978.4       48    SwPowerCap   |======================          |
    3163.280     1320     985.3       48    SwPowerCap   |=====================           |
    3214.079     1320     985.3       48    SwPowerCap   |=====================           |
    3264.858     1335     988.5       48    SwPowerCap   |======================          |
    3315.603     1335     988.5       48    SwPowerCap   |======================          |
    3366.465     1320     989.7       48    SwPowerCap   |=====================           |
    3417.346     1320     989.7       48    SwPowerCap   |=====================           |
    3468.236     1380     984.8       48    SwPowerCap   |======================          |
    3519.136     1380     984.8       48    SwPowerCap   |======================          |
    3570.052     1350     982.4       48    SwPowerCap   |======================          |
    3622.964     1357     982.4       48    SwPowerCap   |======================          |
    3673.858     1357     985.4       48    SwPowerCap   |======================          |
    3724.812     1342     985.4       48    SwPowerCap   |======================          |
    3775.719     1342     984.4       48    SwPowerCap   |======================          |
    3826.654     1395     981.9       48    SwPowerCap   |=======================         |
    3877.550     1395     981.9       48    SwPowerCap   |=======================         |
    3928.413     1372     979.8       48    SwPowerCap   |======================          |
    3979.305     1372     979.8       48    SwPowerCap   |======================          |
    4030.205     1372     986.4       48    SwPowerCap   |======================          |
Average Runtime: 817.211 us
Average Throughput: 1345.44 TFLOP/s
```

</details>

### 16384x16384x16384

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 16384 * 16384
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 5113.861 ms (101 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5036 J (avg 984.9 W over window)
SM Clock: avg 1383.3 MHz sd 85.0 MHz min 1327 MHz max 1965 MHz
Power: avg 912.5 W min 251.7 W max 1012.75 W
Temp: avg 53.2 C min 38 C max 55 C
Throttle: SwPowerCap

Trace (101 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.251     1965     251.7       38          none   |================================|
      51.928     1965     251.7       38          none   |================================|
     102.268     1417     326.0       47    SwPowerCap   |=======================         |
     153.138     1417     326.0       47    SwPowerCap   |=======================         |
     203.470     1402     400.0       48    SwPowerCap   |=======================         |
     254.468     1402     400.0       48    SwPowerCap   |=======================         |
     304.774     1425     481.9       49    SwPowerCap   |=======================         |
     355.723     1425     481.9       49    SwPowerCap   |=======================         |
     405.907     1417     559.3       50    SwPowerCap   |=======================         |
     456.209     1417     559.3       50    SwPowerCap   |=======================         |
     506.337     1327     624.9       51    SwPowerCap   |======================          |
     556.876     1327     624.9       51    SwPowerCap   |======================          |
     607.269     1327     711.1       51    SwPowerCap   |======================          |
     658.322     1327     711.1       51    SwPowerCap   |======================          |
     708.705     1372     784.7       52    SwPowerCap   |======================          |
     759.793     1372     784.7       52    SwPowerCap   |======================          |
     810.528     1395     862.4       53    SwPowerCap   |=======================         |
     860.624     1395     862.4       53    SwPowerCap   |=======================         |
     911.265     1380     924.2       53    SwPowerCap   |======================          |
     962.983     1380     924.2       53    SwPowerCap   |======================          |
    1013.068     1365    1012.8       53    SwPowerCap   |======================          |
    1063.710     1365    1012.8       53    SwPowerCap   |======================          |
    1114.417     1365    1002.1       53    SwPowerCap   |======================          |
    1164.947     1365    1002.1       53    SwPowerCap   |======================          |
    1215.519     1350     998.1       53    SwPowerCap   |======================          |
    1265.785     1350     998.1       53    SwPowerCap   |======================          |
    1316.754     1350     994.0       53    SwPowerCap   |======================          |
    1367.487     1350     994.0       53    SwPowerCap   |======================          |
    1418.364     1365     989.6       53    SwPowerCap   |======================          |
    1469.299     1365     989.6       53    SwPowerCap   |======================          |
    1519.814     1380     989.1       54    SwPowerCap   |======================          |
    1570.193     1380     989.1       54    SwPowerCap   |======================          |
    1620.610     1380     997.9       54    SwPowerCap   |======================          |
    1670.973     1380     997.9       54    SwPowerCap   |======================          |
    1721.442     1380     998.8       54    SwPowerCap   |======================          |
    1772.066     1380     998.8       54    SwPowerCap   |======================          |
    1823.059     1372     996.2       54    SwPowerCap   |======================          |
    1873.522     1372     996.2       54    SwPowerCap   |======================          |
    1924.035     1372     994.5       54    SwPowerCap   |======================          |
    1974.627     1372     994.5       54    SwPowerCap   |======================          |
    2024.871     1365     992.3       54    SwPowerCap   |======================          |
    2075.158     1365     992.3       54    SwPowerCap   |======================          |
    2125.811     1350     992.6       54    SwPowerCap   |======================          |
    2176.290     1350     992.6       54    SwPowerCap   |======================          |
    2226.955     1350     992.5       54    SwPowerCap   |======================          |
    2277.774     1350     992.5       54    SwPowerCap   |======================          |
    2328.405     1380     993.7       54    SwPowerCap   |======================          |
    2378.805     1380     993.7       54    SwPowerCap   |======================          |
    2429.268     1365     993.0       54    SwPowerCap   |======================          |
    2479.875     1365     993.0       54    SwPowerCap   |======================          |
    2530.199     1380     992.7       54    SwPowerCap   |======================          |
    2580.766     1380     992.7       54    SwPowerCap   |======================          |
    2630.881     1350     989.7       54    SwPowerCap   |======================          |
    2681.881     1350     989.7       54    SwPowerCap   |======================          |
    2732.753     1380     990.4       54    SwPowerCap   |======================          |
    2783.355     1380     990.4       54    SwPowerCap   |======================          |
    2834.307     1350     990.1       54    SwPowerCap   |======================          |
    2884.935     1350     990.1       54    SwPowerCap   |======================          |
    2935.693     1380     990.0       54    SwPowerCap   |======================          |
    2986.479     1380     990.0       54    SwPowerCap   |======================          |
    3037.151     1380     989.0       54    SwPowerCap   |======================          |
    3087.863     1380     989.0       54    SwPowerCap   |======================          |
    3138.230     1380     989.0       54    SwPowerCap   |======================          |
    3188.865     1380     989.0       54    SwPowerCap   |======================          |
    3239.708     1380     988.9       55    SwPowerCap   |======================          |
    3290.494     1380     988.9       55    SwPowerCap   |======================          |
    3341.332     1380     987.7       54    SwPowerCap   |======================          |
    3391.818     1380     987.7       54    SwPowerCap   |======================          |
    3442.038     1380     987.8       54    SwPowerCap   |======================          |
    3492.528     1380     987.8       54    SwPowerCap   |======================          |
    3543.008     1350     987.5       54    SwPowerCap   |======================          |
    3593.393     1350     987.5       54    SwPowerCap   |======================          |
    3644.149     1380     988.6       55    SwPowerCap   |======================          |
    3695.027     1380     988.6       55    SwPowerCap   |======================          |
    3745.680     1365     988.4       55    SwPowerCap   |======================          |
    3796.434     1365     988.4       55    SwPowerCap   |======================          |
    3847.336     1380     988.5       55    SwPowerCap   |======================          |
    3898.257     1350     988.5       55    SwPowerCap   |======================          |
    3949.297     1350     988.2       54    SwPowerCap   |======================          |
    3999.820     1350     988.3       54    SwPowerCap   |======================          |
    4050.967     1350     988.3       55    SwPowerCap   |======================          |
    4101.745     1380     988.5       55    SwPowerCap   |======================          |
    4152.197     1380     988.5       55    SwPowerCap   |======================          |
    4202.912     1350     988.4       55    SwPowerCap   |======================          |
    4253.722     1350     988.4       55    SwPowerCap   |======================          |
    4304.461     1372     988.5       55    SwPowerCap   |======================          |
    4355.422     1372     988.5       55    SwPowerCap   |======================          |
    4405.533     1372     988.6       55    SwPowerCap   |======================          |
    4455.932     1372     988.6       55    SwPowerCap   |======================          |
    4506.372     1350     989.1       55    SwPowerCap   |======================          |
    4556.663     1350     989.1       55    SwPowerCap   |======================          |
    4607.306     1380     988.5       55    SwPowerCap   |======================          |
    4657.736     1380     988.5       55    SwPowerCap   |======================          |
    4707.811     1380     988.6       55    SwPowerCap   |======================          |
    4758.537     1380     988.6       55    SwPowerCap   |======================          |
    4808.905     1380     989.0       55    SwPowerCap   |======================          |
    4859.624     1380     989.0       55    SwPowerCap   |======================          |
    4910.036     1365     989.4       55    SwPowerCap   |======================          |
    4960.602     1365     989.4       55    SwPowerCap   |======================          |
    5011.197     1387     988.7       55    SwPowerCap   |=======================         |
    5061.513     1387     988.7       55    SwPowerCap   |=======================         |
Average Runtime: 6165.97 us
Average Throughput: 1426.55 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 5034.737 ms (99 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4961 J (avg 985.4 W over window)
SM Clock: avg 1373.2 MHz sd 105.5 MHz min 1342 MHz max 1965 MHz
Power: avg 910.7 W min 254.867 W max 1019.96 W
Temp: avg 62.8 C min 48 C max 65 C
Throttle: SwPowerCap

Trace (99 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.132     1965     254.9       48          none   |================================|
      51.257     1965     267.9       48          none   |================================|
     102.123     1965     267.9       48          none   |================================|
     153.009     1372     357.8       58    SwPowerCap   |======================          |
     203.878     1372     357.8       58    SwPowerCap   |======================          |
     254.752     1380     433.8       58    SwPowerCap   |======================          |
     305.495     1380     433.8       58    SwPowerCap   |======================          |
     356.375     1380     510.5       60    SwPowerCap   |======================          |
     407.201     1380     510.5       60    SwPowerCap   |======================          |
     458.083     1395     589.6       61    SwPowerCap   |=======================         |
     508.952     1395     589.6       61    SwPowerCap   |=======================         |
     559.867     1395     668.9       62    SwPowerCap   |=======================         |
     610.731     1395     668.9       62    SwPowerCap   |=======================         |
     661.539     1350     738.5       61    SwPowerCap   |======================          |
     712.414     1350     738.5       61    SwPowerCap   |======================          |
     763.179     1342     811.4       62    SwPowerCap   |======================          |
     814.041     1342     811.4       62    SwPowerCap   |======================          |
     864.835     1365     872.6       62    SwPowerCap   |======================          |
     915.673     1365     872.6       62    SwPowerCap   |======================          |
     966.544     1350     956.5       62    SwPowerCap   |======================          |
    1017.442     1350     956.5       62    SwPowerCap   |======================          |
    1068.372     1357    1020.0       63    SwPowerCap   |======================          |
    1119.254     1357    1020.0       63    SwPowerCap   |======================          |
    1170.105     1342    1005.1       63    SwPowerCap   |======================          |
    1220.925     1365    1005.1       63    SwPowerCap   |======================          |
    1271.797     1365    1003.0       63    SwPowerCap   |======================          |
    1322.545     1365    1003.0       63    SwPowerCap   |======================          |
    1373.410     1365    1000.1       63    SwPowerCap   |======================          |
    1424.312     1342     996.0       63    SwPowerCap   |======================          |
    1475.093     1342     996.0       63    SwPowerCap   |======================          |
    1525.842     1357     991.5       63    SwPowerCap   |======================          |
    1576.819     1357     991.5       63    SwPowerCap   |======================          |
    1627.565     1357     992.9       63    SwPowerCap   |======================          |
    1678.489     1357     992.9       63    SwPowerCap   |======================          |
    1729.226     1365     994.3       63    SwPowerCap   |======================          |
    1780.110     1365     994.3       63    SwPowerCap   |======================          |
    1830.856     1350     994.9       63    SwPowerCap   |======================          |
    1881.793     1350     994.9       63    SwPowerCap   |======================          |
    1932.528     1350     996.5       63    SwPowerCap   |======================          |
    1983.467     1350     996.5       63    SwPowerCap   |======================          |
    2034.388     1342     993.2       63    SwPowerCap   |======================          |
    2085.180     1342     993.2       63    SwPowerCap   |======================          |
    2135.992     1357     992.5       64    SwPowerCap   |======================          |
    2186.762     1357     992.5       64    SwPowerCap   |======================          |
    2237.611     1357     993.1       64    SwPowerCap   |======================          |
    2288.436     1357     993.1       64    SwPowerCap   |======================          |
    2339.298     1372     993.2       64    SwPowerCap   |======================          |
    2390.180     1372     993.2       64    SwPowerCap   |======================          |
    2441.045     1342     993.7       64    SwPowerCap   |======================          |
    2491.921     1342     993.7       64    SwPowerCap   |======================          |
    2542.799     1342     993.7       64    SwPowerCap   |======================          |
    2593.653     1342     993.7       64    SwPowerCap   |======================          |
    2644.416     1342     992.4       64    SwPowerCap   |======================          |
    2695.244     1342     992.4       64    SwPowerCap   |======================          |
    2745.993     1350     992.1       64    SwPowerCap   |======================          |
    2796.862     1350     992.1       64    SwPowerCap   |======================          |
    2847.690     1350     992.0       64    SwPowerCap   |======================          |
    2898.550     1350     992.0       64    SwPowerCap   |======================          |
    2949.404     1357     992.2       64    SwPowerCap   |======================          |
    3000.239     1357     992.2       64    SwPowerCap   |======================          |
    3051.134     1342     993.8       64    SwPowerCap   |======================          |
    3101.943     1342     993.8       64    SwPowerCap   |======================          |
    3152.824     1342     993.3       64    SwPowerCap   |======================          |
    3203.586     1342     993.3       64    SwPowerCap   |======================          |
    3254.441     1365     992.7       64    SwPowerCap   |======================          |
    3305.246     1365     992.7       64    SwPowerCap   |======================          |
    3356.107     1365     992.8       64    SwPowerCap   |======================          |
    3406.983     1365     992.8       64    SwPowerCap   |======================          |
    3457.861     1342     991.3       64    SwPowerCap   |======================          |
    3508.735     1342     991.3       64    SwPowerCap   |======================          |
    3559.639     1350     991.5       64    SwPowerCap   |======================          |
    3610.471     1350     991.5       64    SwPowerCap   |======================          |
    3661.248     1342     991.8       64    SwPowerCap   |======================          |
    3712.106     1342     991.8       64    SwPowerCap   |======================          |
    3762.864     1357     992.3       64    SwPowerCap   |======================          |
    3813.727     1357     992.3       64    SwPowerCap   |======================          |
    3864.567     1357     994.1       65    SwPowerCap   |======================          |
    3915.428     1357     994.1       65    SwPowerCap   |======================          |
    3966.288     1342     993.1       64    SwPowerCap   |======================          |
    4017.246     1342     993.1       64    SwPowerCap   |======================          |
    4068.069     1357     991.4       64    SwPowerCap   |======================          |
    4118.864     1357     991.4       64    SwPowerCap   |======================          |
    4169.796     1342     989.8       64    SwPowerCap   |======================          |
    4220.627     1342     989.8       64    SwPowerCap   |======================          |
    4271.502     1357     989.7       65    SwPowerCap   |======================          |
    4322.321     1342     989.7       65    SwPowerCap   |======================          |
    4373.277     1342     989.4       65    SwPowerCap   |======================          |
    4424.211     1357     989.4       65    SwPowerCap   |======================          |
    4475.120     1357     989.0       65    SwPowerCap   |======================          |
    4525.984     1357     989.1       64    SwPowerCap   |======================          |
    4576.862     1357     989.1       64    SwPowerCap   |======================          |
    4627.723     1342     989.8       65    SwPowerCap   |======================          |
    4678.549     1342     989.8       65    SwPowerCap   |======================          |
    4729.426     1342     988.8       65    SwPowerCap   |======================          |
    4780.182     1342     988.8       65    SwPowerCap   |======================          |
    4831.043     1342     985.7       65    SwPowerCap   |======================          |
    4881.866     1342     985.7       65    SwPowerCap   |======================          |
    4932.725     1342     985.9       64    SwPowerCap   |======================          |
    4983.597     1342     985.9       64    SwPowerCap   |======================          |
Average Runtime: 6058.7 us
Average Throughput: 1451.81 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 5012.791 ms (98 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4953 J (avg 988.1 W over window)
SM Clock: avg 1375.8 MHz sd 108.3 MHz min 1297 MHz max 1965 MHz
Power: avg 911.9 W min 251.814 W max 1012.76 W
Temp: avg 57.3 C min 43 C max 59 C
Throttle: SwPowerCap

Trace (98 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.138     1965     251.8       43          none   |================================|
      51.619     1965     251.8       43          none   |================================|
     102.611     1807     307.4       43    SwPowerCap   |=============================   |
     153.606     1807     307.4       43    SwPowerCap   |=============================   |
     204.592     1297     391.0       53    SwPowerCap   |=====================           |
     255.649     1297     391.0       53    SwPowerCap   |=====================           |
     306.644     1297     471.3       54    SwPowerCap   |=====================           |
     357.652     1297     471.3       54    SwPowerCap   |=====================           |
     408.662     1350     545.4       55    SwPowerCap   |======================          |
     459.662     1350     545.4       55    SwPowerCap   |======================          |
     510.671     1402     620.7       56    SwPowerCap   |=======================         |
     561.778     1402     620.7       56    SwPowerCap   |=======================         |
     612.746     1342     697.5       56    SwPowerCap   |======================          |
     663.725     1342     697.5       56    SwPowerCap   |======================          |
     721.872     1342     766.0       56    SwPowerCap   |======================          |
     778.858     1372     838.8       56    SwPowerCap   |======================          |
     829.704     1372     838.8       56    SwPowerCap   |======================          |
     880.607     1342     900.0       57    SwPowerCap   |======================          |
     931.431     1342     900.0       57    SwPowerCap   |======================          |
     982.397     1372     987.3       57    SwPowerCap   |======================          |
    1033.367     1372     987.3       57    SwPowerCap   |======================          |
    1084.278     1365    1012.8       57    SwPowerCap   |======================          |
    1135.195     1365    1012.8       57    SwPowerCap   |======================          |
    1186.153     1357    1004.6       57    SwPowerCap   |======================          |
    1237.111     1357    1004.6       57    SwPowerCap   |======================          |
    1288.102     1342     999.4       58    SwPowerCap   |======================          |
    1339.040     1342     999.4       58    SwPowerCap   |======================          |
    1390.013     1342     996.6       58    SwPowerCap   |======================          |
    1440.987     1342     996.6       58    SwPowerCap   |======================          |
    1491.982     1365     993.5       58    SwPowerCap   |======================          |
    1542.039     1365     993.5       58    SwPowerCap   |======================          |
    1592.790     1372     990.5       58    SwPowerCap   |======================          |
    1643.641     1372     990.5       58    SwPowerCap   |======================          |
    1694.482     1372     992.3       58    SwPowerCap   |======================          |
    1745.331     1372     992.3       58    SwPowerCap   |======================          |
    1796.147     1357     994.6       58    SwPowerCap   |======================          |
    1846.951     1357     994.6       58    SwPowerCap   |======================          |
    1897.800     1372     994.1       58    SwPowerCap   |======================          |
    1948.479     1372     994.1       58    SwPowerCap   |======================          |
    1999.385     1372     994.0       58    SwPowerCap   |======================          |
    2050.065     1372     994.0       58    SwPowerCap   |======================          |
    2108.312     1372     994.3       58    SwPowerCap   |======================          |
    2160.231     1372     994.3       58    SwPowerCap   |======================          |
    2211.373     1342     993.6       58    SwPowerCap   |======================          |
    2262.259     1342     993.6       58    SwPowerCap   |======================          |
    2316.557     1365     993.0       58    SwPowerCap   |======================          |
    2367.397     1365     993.0       58    SwPowerCap   |======================          |
    2418.467     1387     992.7       58    SwPowerCap   |=======================         |
    2469.314     1387     992.7       58    SwPowerCap   |=======================         |
    2520.353     1305     995.0       58    SwPowerCap   |=====================           |
    2571.367     1305     995.0       58    SwPowerCap   |=====================           |
    2622.311     1372     995.2       58    SwPowerCap   |======================          |
    2673.221     1372     995.2       58    SwPowerCap   |======================          |
    2724.125     1342     995.2       58    SwPowerCap   |======================          |
    2775.050     1342     995.2       58    SwPowerCap   |======================          |
    2825.901     1342     994.4       58    SwPowerCap   |======================          |
    2876.932     1342     994.4       58    SwPowerCap   |======================          |
    2927.781     1342     994.2       58    SwPowerCap   |======================          |
    2978.863     1342     994.2       58    SwPowerCap   |======================          |
    3029.724     1342     994.6       58    SwPowerCap   |======================          |
    3080.690     1342     994.6       58    SwPowerCap   |======================          |
    3131.674     1342     994.8       59    SwPowerCap   |======================          |
    3182.592     1372     994.0       59    SwPowerCap   |======================          |
    3233.508     1372     994.0       59    SwPowerCap   |======================          |
    3284.408     1357     994.2       59    SwPowerCap   |======================          |
    3335.346     1357     994.2       59    SwPowerCap   |======================          |
    3386.318     1357     994.7       59    SwPowerCap   |======================          |
    3437.251     1357     994.7       59    SwPowerCap   |======================          |
    3488.147     1357     992.2       59    SwPowerCap   |======================          |
    3538.221     1357     992.2       59    SwPowerCap   |======================          |
    3589.024     1342     992.4       59    SwPowerCap   |======================          |
    3639.972     1342     992.4       59    SwPowerCap   |======================          |
    3690.772     1342     992.8       59    SwPowerCap   |======================          |
    3741.672     1342     992.8       59    SwPowerCap   |======================          |
    3792.474     1357     992.4       59    SwPowerCap   |======================          |
    3843.305     1357     992.4       59    SwPowerCap   |======================          |
    3894.214     1372     993.2       59    SwPowerCap   |======================          |
    3945.009     1372     993.2       59    SwPowerCap   |======================          |
    3995.920     1357     992.3       59    SwPowerCap   |======================          |
    4046.732     1357     992.3       59    SwPowerCap   |======================          |
    4097.577     1342     992.8       59    SwPowerCap   |======================          |
    4148.505     1342     992.8       59    SwPowerCap   |======================          |
    4199.359     1342     992.6       59    SwPowerCap   |======================          |
    4250.216     1342     992.6       59    SwPowerCap   |======================          |
    4301.094     1365     992.9       59    SwPowerCap   |======================          |
    4351.988     1365     992.9       59    SwPowerCap   |======================          |
    4402.878     1342     992.9       59    SwPowerCap   |======================          |
    4453.783     1342     992.9       59    SwPowerCap   |======================          |
    4504.670     1372     992.9       59    SwPowerCap   |======================          |
    4555.566     1372     992.9       59    SwPowerCap   |======================          |
    4606.367     1342     993.4       59    SwPowerCap   |======================          |
    4657.289     1342     993.4       59    SwPowerCap   |======================          |
    4708.080     1365     993.2       59    SwPowerCap   |======================          |
    4758.948     1365     993.2       59    SwPowerCap   |======================          |
    4809.718     1372     993.8       59    SwPowerCap   |======================          |
    4860.522     1372     993.8       59    SwPowerCap   |======================          |
    4911.374     1342     993.3       59    SwPowerCap   |======================          |
    4962.113     1342     993.3       59    SwPowerCap   |======================          |
Average Runtime: 5992.96 us
Average Throughput: 1467.74 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 5140.895 ms (101 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5112 J (avg 994.4 W over window)
SM Clock: avg 1337.4 MHz sd 98.5 MHz min 1297 MHz max 1965 MHz
Power: avg 914.4 W min 271.465 W max 1004.79 W
Temp: avg 58.5 C min 45 C max 60 C
Throttle: SwPowerCap

Trace (101 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.145     1965     271.5       45          none   |================================|
      51.851     1965     271.5       45          none   |================================|
     102.872     1575     343.3       51          none   |==========================      |
     153.625     1575     343.3       51          none   |==========================      |
     204.562     1357     416.3       54    SwPowerCap   |======================          |
     255.338     1357     416.3       54    SwPowerCap   |======================          |
     306.345     1402     494.0       56    SwPowerCap   |=======================         |
     357.120     1402     494.0       56    SwPowerCap   |=======================         |
     408.150     1387     571.3       57    SwPowerCap   |=======================         |
     458.947     1387     571.3       57    SwPowerCap   |=======================         |
     510.015     1342     646.6       57    SwPowerCap   |======================          |
     560.811     1342     646.6       57    SwPowerCap   |======================          |
     611.841     1297     705.3       57    SwPowerCap   |=====================           |
     662.697     1297     705.3       57    SwPowerCap   |=====================           |
     713.778     1305     776.0       57    SwPowerCap   |=====================           |
     764.548     1305     776.0       57    SwPowerCap   |=====================           |
     815.551     1335     857.7       58    SwPowerCap   |======================          |
     866.316     1335     857.7       58    SwPowerCap   |======================          |
     917.253     1327     930.1       58    SwPowerCap   |======================          |
     968.002     1327     930.1       58    SwPowerCap   |======================          |
    1019.024     1305     988.1       59    SwPowerCap   |=====================           |
    1069.807     1305     988.1       59    SwPowerCap   |=====================           |
    1120.749     1305    1004.8       58    SwPowerCap   |=====================           |
    1171.494     1305    1004.8       58    SwPowerCap   |=====================           |
    1222.428     1305    1003.0       59    SwPowerCap   |=====================           |
    1273.202     1305    1003.0       59    SwPowerCap   |=====================           |
    1324.169     1327     997.6       58    SwPowerCap   |======================          |
    1374.959     1327     997.6       58    SwPowerCap   |======================          |
    1425.879     1305     994.4       59    SwPowerCap   |=====================           |
    1476.775     1305     994.4       59    SwPowerCap   |=====================           |
    1527.702     1327     989.7       59    SwPowerCap   |======================          |
    1578.608     1327     989.7       59    SwPowerCap   |======================          |
    1629.493     1305     994.1       59    SwPowerCap   |=====================           |
    1680.418     1305     994.1       59    SwPowerCap   |=====================           |
    1731.312     1305     995.1       59    SwPowerCap   |=====================           |
    1782.177     1305     995.1       59    SwPowerCap   |=====================           |
    1833.100     1342     995.8       59    SwPowerCap   |======================          |
    1883.851     1342     995.8       59    SwPowerCap   |======================          |
    1934.753     1327     996.2       59    SwPowerCap   |======================          |
    1985.638     1305     996.2       59    SwPowerCap   |=====================           |
    2036.547     1305     993.5       59    SwPowerCap   |=====================           |
    2087.471     1335     993.5       59    SwPowerCap   |======================          |
    2138.338     1335     994.5       59    SwPowerCap   |======================          |
    2189.322     1305     994.5       59    SwPowerCap   |=====================           |
    2240.159     1305     994.5       59    SwPowerCap   |=====================           |
    2291.099     1305     995.4       59    SwPowerCap   |=====================           |
    2341.934     1305     995.4       59    SwPowerCap   |=====================           |
    2392.885     1305     994.3       59    SwPowerCap   |=====================           |
    2443.748     1305     994.3       59    SwPowerCap   |=====================           |
    2494.697     1305     992.6       59    SwPowerCap   |=====================           |
    2545.620     1305     992.6       59    SwPowerCap   |=====================           |
    2596.568     1335     992.4       59    SwPowerCap   |======================          |
    2647.493     1335     992.4       59    SwPowerCap   |======================          |
    2697.522     1335     992.6       59    SwPowerCap   |======================          |
    2748.414     1335     992.6       59    SwPowerCap   |======================          |
    2799.301     1305     992.0       59    SwPowerCap   |=====================           |
    2850.191     1305     992.0       59    SwPowerCap   |=====================           |
    2901.023     1305     991.7       59    SwPowerCap   |=====================           |
    2951.931     1305     991.7       59    SwPowerCap   |=====================           |
    3002.759     1305     992.7       59    SwPowerCap   |=====================           |
    3053.692     1305     992.7       59    SwPowerCap   |=====================           |
    3104.633     1342     991.9       59    SwPowerCap   |======================          |
    3155.496     1342     991.9       59    SwPowerCap   |======================          |
    3206.412     1305     989.7       59    SwPowerCap   |=====================           |
    3257.210     1305     989.7       59    SwPowerCap   |=====================           |
    3308.138     1342     988.5       59    SwPowerCap   |======================          |
    3359.006     1342     988.5       59    SwPowerCap   |======================          |
    3409.875     1305     988.5       60    SwPowerCap   |=====================           |
    3460.747     1305     988.5       60    SwPowerCap   |=====================           |
    3511.654     1305     988.9       60    SwPowerCap   |=====================           |
    3562.548     1305     988.9       60    SwPowerCap   |=====================           |
    3613.459     1305     988.3       60    SwPowerCap   |=====================           |
    3664.490     1305     988.3       60    SwPowerCap   |=====================           |
    3715.373     1305     988.4       60    SwPowerCap   |=====================           |
    3766.269     1305     988.4       60    SwPowerCap   |=====================           |
    3817.117     1327     987.4       60    SwPowerCap   |======================          |
    3867.866     1327     987.4       60    SwPowerCap   |======================          |
    3918.715     1327     986.6       60    SwPowerCap   |======================          |
    3969.490     1327     986.6       60    SwPowerCap   |======================          |
    4020.497     1327     986.5       60    SwPowerCap   |======================          |
    4071.267     1327     986.5       60    SwPowerCap   |======================          |
    4122.224     1305     985.9       60    SwPowerCap   |=====================           |
    4172.991     1305     985.9       60    SwPowerCap   |=====================           |
    4223.901     1305     986.4       60    SwPowerCap   |=====================           |
    4274.618     1305     986.4       60    SwPowerCap   |=====================           |
    4325.628     1305     986.2       60    SwPowerCap   |=====================           |
    4376.404     1305     986.2       60    SwPowerCap   |=====================           |
    4427.468     1357     988.7       60    SwPowerCap   |======================          |
    4478.258     1357     988.7       60    SwPowerCap   |======================          |
    4529.282     1327     989.4       60    SwPowerCap   |======================          |
    4580.051     1327     989.4       60    SwPowerCap   |======================          |
    4631.133     1305     990.2       60    SwPowerCap   |=====================           |
    4681.991     1305     990.2       60    SwPowerCap   |=====================           |
    4733.018     1305     990.2       60    SwPowerCap   |=====================           |
    4783.809     1305     990.2       60    SwPowerCap   |=====================           |
    4834.747     1305     992.1       60    SwPowerCap   |=====================           |
    4886.494     1305     992.1       60    SwPowerCap   |=====================           |
    4937.404     1305     992.6       60    SwPowerCap   |=====================           |
    4988.174     1305     992.6       60    SwPowerCap   |=====================           |
    5039.182     1305     993.2       60    SwPowerCap   |=====================           |
    5089.934     1305     993.2       60    SwPowerCap   |=====================           |
Average Runtime: 6148.27 us
Average Throughput: 1430.66 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 4938.356 ms (97 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4942 J (avg 1000.8 W over window)
SM Clock: avg 1404.0 MHz sd 117.3 MHz min 1290 MHz max 1965 MHz
Power: avg 912.2 W min 263.889 W max 1008.78 W
Temp: avg 56.8 C min 42 C max 59 C
Throttle: SwPowerCap

Trace (97 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.202     1965     263.9       42          none   |================================|
      51.939     1965     263.9       42          none   |================================|
     102.856     1965     321.9       53          none   |================================|
     153.693     1965     321.9       53          none   |================================|
     204.675     1387     406.3       53    SwPowerCap   |=======================         |
     255.435     1387     406.3       53    SwPowerCap   |=======================         |
     306.325     1410     479.5       52    SwPowerCap   |=======================         |
     357.097     1410     479.5       52    SwPowerCap   |=======================         |
     408.029     1402     556.1       54    SwPowerCap   |=======================         |
     458.855     1402     556.1       54    SwPowerCap   |=======================         |
     509.822     1410     634.6       55    SwPowerCap   |=======================         |
     560.579     1410     634.6       55    SwPowerCap   |=======================         |
     611.532     1290     704.4       54    SwPowerCap   |=====================           |
     662.371     1290     704.4       54    SwPowerCap   |=====================           |
     713.289     1380     774.6       55    SwPowerCap   |======================          |
     764.090     1380     774.6       55    SwPowerCap   |======================          |
     814.919     1380     849.8       56    SwPowerCap   |======================          |
     865.913     1380     849.8       56    SwPowerCap   |======================          |
     916.728     1387     908.8       56    SwPowerCap   |=======================         |
     967.551     1387     908.8       56    SwPowerCap   |=======================         |
    1018.390     1387     993.6       56    SwPowerCap   |=======================         |
    1069.292     1387     993.6       56    SwPowerCap   |=======================         |
    1120.055     1387    1008.8       57    SwPowerCap   |=======================         |
    1171.023     1387    1008.8       57    SwPowerCap   |=======================         |
    1221.864     1380    1001.1       57    SwPowerCap   |======================          |
    1272.851     1380    1001.1       57    SwPowerCap   |======================          |
    1323.631     1380     998.1       57    SwPowerCap   |======================          |
    1374.607     1380     998.1       57    SwPowerCap   |======================          |
    1425.383     1380     994.8       57    SwPowerCap   |======================          |
    1476.334     1380     994.8       57    SwPowerCap   |======================          |
    1527.115     1380     991.6       57    SwPowerCap   |======================          |
    1578.122     1380     991.1       57    SwPowerCap   |======================          |
    1628.934     1380     991.1       57    SwPowerCap   |======================          |
    1679.916     1387     996.1       57    SwPowerCap   |=======================         |
    1730.726     1387     996.1       57    SwPowerCap   |=======================         |
    1781.702     1380     996.9       57    SwPowerCap   |======================          |
    1832.524     1380     996.9       57    SwPowerCap   |======================          |
    1883.457     1380     996.6       57    SwPowerCap   |======================          |
    1934.294     1380     996.6       57    SwPowerCap   |======================          |
    1985.133     1380     996.2       57    SwPowerCap   |======================          |
    2035.973     1380     996.2       57    SwPowerCap   |======================          |
    2086.923     1380     995.6       57    SwPowerCap   |======================          |
    2137.690     1380     995.6       57    SwPowerCap   |======================          |
    2188.658     1380     995.6       58    SwPowerCap   |======================          |
    2239.454     1380     995.6       58    SwPowerCap   |======================          |
    2290.380     1380     995.8       58    SwPowerCap   |======================          |
    2341.172     1380     995.8       58    SwPowerCap   |======================          |
    2392.171     1380     995.9       58    SwPowerCap   |======================          |
    2443.007     1380     995.9       58    SwPowerCap   |======================          |
    2494.006     1380     996.0       58    SwPowerCap   |======================          |
    2544.836     1380     996.0       58    SwPowerCap   |======================          |
    2596.746     1380     996.1       58    SwPowerCap   |======================          |
    2647.558     1380     996.1       58    SwPowerCap   |======================          |
    2698.529     1380     995.3       58    SwPowerCap   |======================          |
    2749.394     1380     995.3       58    SwPowerCap   |======================          |
    2800.412     1380     994.7       58    SwPowerCap   |======================          |
    2851.469     1380     994.7       58    SwPowerCap   |======================          |
    2902.396     1380     994.9       58    SwPowerCap   |======================          |
    2953.262     1380     994.9       58    SwPowerCap   |======================          |
    3004.022     1380     995.4       58    SwPowerCap   |======================          |
    3054.873     1380     995.4       58    SwPowerCap   |======================          |
    3105.828     1380     995.1       58    SwPowerCap   |======================          |
    3156.606     1380     995.1       58    SwPowerCap   |======================          |
    3207.610     1380     995.3       58    SwPowerCap   |======================          |
    3258.454     1380     995.3       58    SwPowerCap   |======================          |
    3309.431     1380     995.5       58    SwPowerCap   |======================          |
    3360.244     1380     995.5       58    SwPowerCap   |======================          |
    3411.237     1380     995.7       58    SwPowerCap   |======================          |
    3462.077     1380     995.7       58    SwPowerCap   |======================          |
    3513.078     1380     995.7       58    SwPowerCap   |======================          |
    3563.907     1380     995.7       58    SwPowerCap   |======================          |
    3614.905     1372     995.7       58    SwPowerCap   |======================          |
    3665.729     1372     995.7       58    SwPowerCap   |======================          |
    3716.718     1380     996.7       58    SwPowerCap   |======================          |
    3767.543     1380     996.7       58    SwPowerCap   |======================          |
    3818.540     1380     996.4       58    SwPowerCap   |======================          |
    3869.548     1380     996.4       58    SwPowerCap   |======================          |
    3920.483     1357     995.4       58    SwPowerCap   |======================          |
    3971.277     1357     995.4       58    SwPowerCap   |======================          |
    4022.122     1380     995.0       58    SwPowerCap   |======================          |
    4072.931     1380     995.0       58    SwPowerCap   |======================          |
    4123.833     1387     995.5       58    SwPowerCap   |=======================         |
    4174.661     1387     995.5       58    SwPowerCap   |=======================         |
    4225.619     1380     994.8       58    SwPowerCap   |======================          |
    4276.462     1380     994.8       58    SwPowerCap   |======================          |
    4327.477     1387     994.9       59    SwPowerCap   |=======================         |
    4378.330     1380     994.9       59    SwPowerCap   |======================          |
    4429.279     1380     995.2       58    SwPowerCap   |======================          |
    4480.058     1380     995.2       58    SwPowerCap   |======================          |
    4531.038     1380     995.1       59    SwPowerCap   |======================          |
    4581.872     1380     995.1       59    SwPowerCap   |======================          |
    4632.871     1380     995.1       59    SwPowerCap   |======================          |
    4683.700     1380     994.7       59    SwPowerCap   |======================          |
    4734.698     1380     994.7       59    SwPowerCap   |======================          |
    4785.530     1372     994.7       59    SwPowerCap   |======================          |
    4836.507     1372     994.7       59    SwPowerCap   |======================          |
    4887.465     1372     995.2       59    SwPowerCap   |======================          |
Average Runtime: 5926.5 us
Average Throughput: 1484.2 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4993.934 ms (98 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4938 J (avg 988.8 W over window)
SM Clock: avg 1351.4 MHz sd 95.2 MHz min 1245 MHz max 1965 MHz
Power: avg 910.0 W min 253.017 W max 1005.73 W
Temp: avg 51.8 C min 36 C max 54 C
Throttle: SwPowerCap

Trace (98 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.123     1965     253.0       36          none   |================================|
      51.940     1965     253.0       36          none   |================================|
     102.868     1417     316.9       46    SwPowerCap   |=======================         |
     153.700     1417     316.9       46    SwPowerCap   |=======================         |
     204.694     1402     398.2       46    SwPowerCap   |=======================         |
     255.510     1402     398.2       46    SwPowerCap   |=======================         |
     306.551     1425     478.7       48    SwPowerCap   |=======================         |
     357.393     1425     478.7       48    SwPowerCap   |=======================         |
     407.463     1432     573.3       49    SwPowerCap   |=======================         |
     458.306     1432     573.3       49    SwPowerCap   |=======================         |
     509.331     1245     649.6       49    SwPowerCap   |====================            |
     560.165     1245     649.6       49    SwPowerCap   |====================            |
     610.226     1297     708.6       49    SwPowerCap   |=====================           |
     661.044     1297     708.6       49    SwPowerCap   |=====================           |
     711.096     1305     789.8       50    SwPowerCap   |=====================           |
     761.860     1305     789.8       50    SwPowerCap   |=====================           |
     812.881     1342     863.8       50    SwPowerCap   |======================          |
     863.631     1342     863.8       50    SwPowerCap   |======================          |
     914.561     1365     937.8       51    SwPowerCap   |======================          |
     965.321     1365     937.8       51    SwPowerCap   |======================          |
    1016.169     1305     994.6       51    SwPowerCap   |=====================           |
    1066.921     1305     994.6       51    SwPowerCap   |=====================           |
    1117.787     1357    1005.7       51    SwPowerCap   |======================          |
    1168.553     1357    1005.7       51    SwPowerCap   |======================          |
    1224.552     1357    1001.5       51    SwPowerCap   |======================          |
    1275.408     1357    1001.5       51    SwPowerCap   |======================          |
    1326.411     1342     995.9       52    SwPowerCap   |======================          |
    1377.199     1342     995.9       52    SwPowerCap   |======================          |
    1428.076     1365     990.6       52    SwPowerCap   |======================          |
    1479.043     1365     990.6       52    SwPowerCap   |======================          |
    1529.904     1342     986.9       52    SwPowerCap   |======================          |
    1580.889     1342     986.9       52    SwPowerCap   |======================          |
    1631.730     1365     992.4       52    SwPowerCap   |======================          |
    1681.788     1365     992.4       52    SwPowerCap   |======================          |
    1732.611     1342     993.8       52    SwPowerCap   |======================          |
    1783.654     1342     993.8       52    SwPowerCap   |======================          |
    1834.474     1342     991.1       52    SwPowerCap   |======================          |
    1885.471     1342     991.1       52    SwPowerCap   |======================          |
    1936.312     1305     989.7       52    SwPowerCap   |=====================           |
    1987.221     1305     989.7       52    SwPowerCap   |=====================           |
    2038.090     1357     990.3       53    SwPowerCap   |======================          |
    2089.003     1357     990.3       53    SwPowerCap   |======================          |
    2139.898     1357     990.7       53    SwPowerCap   |======================          |
    2190.916     1357     990.7       53    SwPowerCap   |======================          |
    2241.741     1305     990.8       53    SwPowerCap   |=====================           |
    2292.784     1305     990.8       53    SwPowerCap   |=====================           |
    2343.618     1305     991.5       53    SwPowerCap   |=====================           |
    2393.664     1305     991.5       53    SwPowerCap   |=====================           |
    2444.465     1305     989.5       53    SwPowerCap   |=====================           |
    2495.537     1305     989.5       53    SwPowerCap   |=====================           |
    2546.324     1305     989.1       53    SwPowerCap   |=====================           |
    2596.370     1305     989.1       53    SwPowerCap   |=====================           |
    2648.192     1357     987.3       53    SwPowerCap   |======================          |
    2698.456     1305     987.3       53    SwPowerCap   |=====================           |
    2749.291     1305     987.2       53    SwPowerCap   |=====================           |
    2800.357     1342     989.6       53    SwPowerCap   |======================          |
    2851.193     1342     989.6       53    SwPowerCap   |======================          |
    2902.235     1305     990.9       53    SwPowerCap   |=====================           |
    2953.063     1305     990.9       53    SwPowerCap   |=====================           |
    3004.007     1342     990.4       53    SwPowerCap   |======================          |
    3054.858     1342     990.4       53    SwPowerCap   |======================          |
    3105.783     1357     987.8       53    SwPowerCap   |======================          |
    3156.633     1357     987.8       53    SwPowerCap   |======================          |
    3207.666     1342     987.7       53    SwPowerCap   |======================          |
    3258.466     1342     987.7       53    SwPowerCap   |======================          |
    3309.511     1365     989.2       53    SwPowerCap   |======================          |
    3360.339     1365     989.2       53    SwPowerCap   |======================          |
    3411.419     1305     989.5       54    SwPowerCap   |=====================           |
    3462.275     1305     989.5       54    SwPowerCap   |=====================           |
    3513.342     1342     989.4       54    SwPowerCap   |======================          |
    3564.198     1342     989.4       54    SwPowerCap   |======================          |
    3615.281     1305     989.7       53    SwPowerCap   |=====================           |
    3666.130     1305     989.7       53    SwPowerCap   |=====================           |
    3716.343     1342     988.1       53    SwPowerCap   |======================          |
    3767.216     1342     988.1       53    SwPowerCap   |======================          |
    3818.234     1357     989.6       53    SwPowerCap   |======================          |
    3877.075     1357     989.6       53    SwPowerCap   |======================          |
    3927.923     1342     989.0       54    SwPowerCap   |======================          |
    3978.655     1342     989.0       54    SwPowerCap   |======================          |
    4029.391     1305     989.5       54    SwPowerCap   |=====================           |
    4080.052     1305     989.5       54    SwPowerCap   |=====================           |
    4130.868     1305     990.4       54    SwPowerCap   |=====================           |
    4181.592     1305     990.4       54    SwPowerCap   |=====================           |
    4232.515     1305     988.2       54    SwPowerCap   |=====================           |
    4283.213     1305     988.2       54    SwPowerCap   |=====================           |
    4334.059     1342     984.9       53    SwPowerCap   |======================          |
    4384.794     1342     984.9       53    SwPowerCap   |======================          |
    4435.708     1357     985.1       54    SwPowerCap   |======================          |
    4486.347     1357     985.1       54    SwPowerCap   |======================          |
    4537.204     1357     986.3       54    SwPowerCap   |======================          |
    4587.906     1357     986.3       54    SwPowerCap   |======================          |
    4638.785     1342     988.1       54    SwPowerCap   |======================          |
    4689.625     1342     988.1       54    SwPowerCap   |======================          |
    4740.499     1305     991.0       54    SwPowerCap   |=====================           |
    4791.207     1305     991.0       54    SwPowerCap   |=====================           |
    4842.053     1342     988.0       54    SwPowerCap   |======================          |
    4892.782     1342     988.0       54    SwPowerCap   |======================          |
    4943.562     1357     986.4       54    SwPowerCap   |======================          |
Average Runtime: 5971.8 us
Average Throughput: 1472.94 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 5037.237 ms (99 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4959 J (avg 984.6 W over window)
SM Clock: avg 1416.0 MHz sd 81.2 MHz min 1372 MHz max 1965 MHz
Power: avg 908.2 W min 250.764 W max 1005.48 W
Temp: avg 49.2 C min 34 C max 51 C
Throttle: SwPowerCap

Trace (99 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.137     1965     250.8       34          none   |================================|
      52.069     1965     250.8       34          none   |================================|
     103.058     1500     315.5       34          none   |========================        |
     153.810     1500     315.5       34          none   |========================        |
     204.805     1432     394.4       44    SwPowerCap   |=======================         |
     255.568     1432     394.4       44    SwPowerCap   |=======================         |
     306.497     1462     470.1       46    SwPowerCap   |========================        |
     357.328     1462     470.1       46    SwPowerCap   |========================        |
     408.381     1417     551.8       47    SwPowerCap   |=======================         |
     459.148     1417     551.8       47    SwPowerCap   |=======================         |
     510.185     1395     627.0       47    SwPowerCap   |=======================         |
     560.969     1395     627.0       47    SwPowerCap   |=======================         |
     611.840     1387     688.1       48    SwPowerCap   |=======================         |
     662.605     1387     688.1       48    SwPowerCap   |=======================         |
     713.561     1402     771.3       48    SwPowerCap   |=======================         |
     764.350     1402     771.3       48    SwPowerCap   |=======================         |
     815.306     1410     845.2       48    SwPowerCap   |=======================         |
     866.152     1410     845.2       48    SwPowerCap   |=======================         |
     917.067     1410     919.9       49    SwPowerCap   |=======================         |
     967.937     1410     919.9       49    SwPowerCap   |=======================         |
    1018.801     1395     979.5       49    SwPowerCap   |=======================         |
    1069.678     1395     979.5       49    SwPowerCap   |=======================         |
    1120.564     1402    1005.5       49    SwPowerCap   |=======================         |
    1172.446     1402    1005.5       49    SwPowerCap   |=======================         |
    1223.173     1410     997.1       49    SwPowerCap   |=======================         |
    1273.987     1410     997.1       49    SwPowerCap   |=======================         |
    1324.679     1410     993.4       49    SwPowerCap   |=======================         |
    1375.649     1410     993.4       49    SwPowerCap   |=======================         |
    1426.418     1410     989.3       50    SwPowerCap   |=======================         |
    1477.182     1410     989.3       50    SwPowerCap   |=======================         |
    1527.995     1410     987.1       50    SwPowerCap   |=======================         |
    1578.674     1387     991.2       50    SwPowerCap   |=======================         |
    1629.474     1387     991.2       50    SwPowerCap   |=======================         |
    1680.242     1410     991.4       50    SwPowerCap   |=======================         |
    1731.051     1410     991.4       50    SwPowerCap   |=======================         |
    1781.881     1387     992.2       50    SwPowerCap   |=======================         |
    1832.678     1387     992.2       50    SwPowerCap   |=======================         |
    1883.499     1402     991.0       50    SwPowerCap   |=======================         |
    1934.297     1402     991.0       50    SwPowerCap   |=======================         |
    1985.118     1395     989.8       50    SwPowerCap   |=======================         |
    2035.967     1395     989.8       50    SwPowerCap   |=======================         |
    2086.845     1402     990.0       50    SwPowerCap   |=======================         |
    2137.720     1402     990.0       50    SwPowerCap   |=======================         |
    2188.578     1387     991.3       50    SwPowerCap   |=======================         |
    2239.360     1387     991.3       50    SwPowerCap   |=======================         |
    2290.242     1402     989.5       50    SwPowerCap   |=======================         |
    2340.977     1402     989.5       50    SwPowerCap   |=======================         |
    2391.974     1387     989.2       50    SwPowerCap   |=======================         |
    2442.823     1387     989.2       50    SwPowerCap   |=======================         |
    2493.618     1402     988.1       50    SwPowerCap   |=======================         |
    2544.440     1402     988.1       50    SwPowerCap   |=======================         |
    2595.189     1402     987.1       50    SwPowerCap   |=======================         |
    2646.056     1402     987.1       50    SwPowerCap   |=======================         |
    2696.859     1372     989.5       50    SwPowerCap   |======================          |
    2747.690     1372     989.5       50    SwPowerCap   |======================          |
    2798.562     1395     988.3       50    SwPowerCap   |=======================         |
    2849.434     1395     988.3       50    SwPowerCap   |=======================         |
    2900.360     1395     988.0       50    SwPowerCap   |=======================         |
    2951.178     1395     988.0       50    SwPowerCap   |=======================         |
    3002.014     1417     988.4       50    SwPowerCap   |=======================         |
    3052.906     1417     988.4       50    SwPowerCap   |=======================         |
    3103.783     1410     991.5       51    SwPowerCap   |=======================         |
    3154.685     1410     991.5       51    SwPowerCap   |=======================         |
    3205.531     1410     990.5       51    SwPowerCap   |=======================         |
    3256.306     1410     990.5       51    SwPowerCap   |=======================         |
    3307.188     1410     991.7       51    SwPowerCap   |=======================         |
    3357.939     1410     991.7       51    SwPowerCap   |=======================         |
    3408.801     1387     991.7       51    SwPowerCap   |=======================         |
    3459.514     1387     991.7       51    SwPowerCap   |=======================         |
    3510.424     1402     991.2       51    SwPowerCap   |=======================         |
    3561.126     1402     991.2       51    SwPowerCap   |=======================         |
    3612.031     1387     991.8       51    SwPowerCap   |=======================         |
    3662.683     1387     991.8       51    SwPowerCap   |=======================         |
    3713.598     1410     988.9       51    SwPowerCap   |=======================         |
    3764.309     1410     988.9       51    SwPowerCap   |=======================         |
    3815.272     1395     989.4       51    SwPowerCap   |=======================         |
    3865.985     1395     989.4       51    SwPowerCap   |=======================         |
    3917.060     1387     990.6       51    SwPowerCap   |=======================         |
    3967.746     1387     990.6       51    SwPowerCap   |=======================         |
    4018.695     1402     991.3       51    SwPowerCap   |=======================         |
    4069.390     1402     991.3       51    SwPowerCap   |=======================         |
    4120.417     1395     989.4       51    SwPowerCap   |=======================         |
    4171.111     1395     989.4       51    SwPowerCap   |=======================         |
    4222.055     1410     989.6       51    SwPowerCap   |=======================         |
    4272.778     1410     989.6       51    SwPowerCap   |=======================         |
    4323.673     1402     989.4       51    SwPowerCap   |=======================         |
    4374.534     1402     989.4       51    SwPowerCap   |=======================         |
    4425.488     1395     989.1       51    SwPowerCap   |=======================         |
    4476.182     1395     989.1       51    SwPowerCap   |=======================         |
    4528.123     1402     990.3       51    SwPowerCap   |=======================         |
    4579.818     1410     990.1       51    SwPowerCap   |=======================         |
    4630.695     1410     990.1       51    SwPowerCap   |=======================         |
    4681.374     1410     991.3       51    SwPowerCap   |=======================         |
    4732.342     1410     991.3       51    SwPowerCap   |=======================         |
    4783.064     1395     991.2       51    SwPowerCap   |=======================         |
    4834.059     1395     991.2       51    SwPowerCap   |=======================         |
    4884.765     1417     990.5       51    SwPowerCap   |=======================         |
    4935.763     1417     990.5       51    SwPowerCap   |=======================         |
    4986.481     1402     990.0       51    SwPowerCap   |=======================         |
Average Runtime: 6013.24 us
Average Throughput: 1462.79 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 5039.321 ms (99 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5013 J (avg 994.8 W over window)
SM Clock: avg 1298.4 MHz sd 122.3 MHz min 1222 MHz max 1965 MHz
Power: avg 910.6 W min 249.876 W max 1012 W
Temp: avg 47.0 C min 32 C max 49 C
Throttle: SwPowerCap

Trace (99 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.170     1965     249.9       32          none   |================================|
      51.557     1965     285.3       33          none   |================================|
     102.484     1965     285.3       33          none   |================================|
     153.467     1305     355.8       42          none   |=====================           |
     204.392     1305     355.8       42          none   |=====================           |
     255.354     1357     442.1       43    SwPowerCap   |======================          |
     306.350     1357     442.1       43    SwPowerCap   |======================          |
     357.336     1402     511.3       44    SwPowerCap   |=======================         |
     408.050     1402     511.3       44    SwPowerCap   |=======================         |
     459.015     1305     601.3       45    SwPowerCap   |=====================           |
     509.766     1305     601.3       45    SwPowerCap   |=====================           |
     560.765     1222     663.5       45    SwPowerCap   |====================            |
     611.514     1222     663.5       45    SwPowerCap   |====================            |
     662.319     1290     737.4       45    SwPowerCap   |=====================           |
     713.082     1290     737.4       45    SwPowerCap   |=====================           |
     763.921     1290     805.0       46    SwPowerCap   |=====================           |
     814.639     1290     805.0       46    SwPowerCap   |=====================           |
     865.491     1282     878.7       46    SwPowerCap   |=====================           |
     916.255     1282     878.7       46    SwPowerCap   |=====================           |
     967.226     1305     967.9       46    SwPowerCap   |=====================           |
    1017.955     1305     967.9       46    SwPowerCap   |=====================           |
    1068.974     1305    1012.0       47    SwPowerCap   |=====================           |
    1119.688     1305    1012.0       47    SwPowerCap   |=====================           |
    1170.760     1237     998.0       47    SwPowerCap   |====================            |
    1221.495     1237     998.0       47    SwPowerCap   |====================            |
    1271.773     1275     995.9       47    SwPowerCap   |=====================           |
    1322.554     1275     995.9       47    SwPowerCap   |=====================           |
    1373.637     1245     990.6       47    SwPowerCap   |====================            |
    1425.397     1245     990.6       47    SwPowerCap   |====================            |
    1477.418     1305     988.7       47    SwPowerCap   |=====================           |
    1528.182     1305     988.7       47    SwPowerCap   |=====================           |
    1579.223     1305     990.5       47    SwPowerCap   |=====================           |
    1629.989     1305     990.5       47    SwPowerCap   |=====================           |
    1680.980     1297     992.5       47    SwPowerCap   |=====================           |
    1731.740     1297     992.5       47    SwPowerCap   |=====================           |
    1782.615     1252     992.3       47    SwPowerCap   |====================            |
    1833.380     1252     992.3       47    SwPowerCap   |====================            |
    1884.231     1245     992.4       48    SwPowerCap   |====================            |
    1934.991     1245     992.4       48    SwPowerCap   |====================            |
    1985.962     1245     992.0       48    SwPowerCap   |====================            |
    2036.742     1245     992.0       48    SwPowerCap   |====================            |
    2086.827     1282     992.5       48    SwPowerCap   |=====================           |
    2137.609     1275     992.5       48    SwPowerCap   |=====================           |
    2188.707     1275     993.1       48    SwPowerCap   |=====================           |
    2239.504     1237     993.1       48    SwPowerCap   |====================            |
    2290.644     1237     993.2       48    SwPowerCap   |====================            |
    2341.401     1275     992.3       48    SwPowerCap   |=====================           |
    2392.442     1275     992.3       48    SwPowerCap   |=====================           |
    2443.210     1245     992.5       48    SwPowerCap   |====================            |
    2494.283     1245     992.5       48    SwPowerCap   |====================            |
    2545.031     1305     992.5       48    SwPowerCap   |=====================           |
    2596.098     1305     992.5       48    SwPowerCap   |=====================           |
    2646.901     1245     992.7       48    SwPowerCap   |====================            |
    2697.838     1245     992.7       48    SwPowerCap   |====================            |
    2748.640     1252     993.0       48    SwPowerCap   |====================            |
    2799.525     1252     993.0       48    SwPowerCap   |====================            |
    2850.432     1245     992.4       48    SwPowerCap   |====================            |
    2901.353     1245     992.4       48    SwPowerCap   |====================            |
    2952.142     1282     992.4       48    SwPowerCap   |=====================           |
    3003.079     1282     992.4       48    SwPowerCap   |=====================           |
    3053.898     1290     991.7       48    SwPowerCap   |=====================           |
    3104.998     1290     991.7       48    SwPowerCap   |=====================           |
    3155.792     1245     991.7       48    SwPowerCap   |====================            |
    3206.851     1245     991.7       48    SwPowerCap   |====================            |
    3257.592     1305     991.1       48    SwPowerCap   |=====================           |
    3308.741     1305     991.1       48    SwPowerCap   |=====================           |
    3359.495     1290     991.7       48    SwPowerCap   |=====================           |
    3410.569     1290     991.7       48    SwPowerCap   |=====================           |
    3462.344     1275     991.7       48    SwPowerCap   |=====================           |
    3513.418     1275     991.7       48    SwPowerCap   |=====================           |
    3564.155     1297     990.2       48    SwPowerCap   |=====================           |
    3615.179     1297     990.2       48    SwPowerCap   |=====================           |
    3665.971     1275     990.3       48    SwPowerCap   |=====================           |
    3716.982     1275     990.3       48    SwPowerCap   |=====================           |
    3767.769     1297     989.7       48    SwPowerCap   |=====================           |
    3818.632     1297     989.7       48    SwPowerCap   |=====================           |
    3869.406     1297     990.8       48    SwPowerCap   |=====================           |
    3920.254     1297     990.8       48    SwPowerCap   |=====================           |
    3971.052     1245     990.9       49    SwPowerCap   |====================            |
    4022.066     1245     990.9       49    SwPowerCap   |====================            |
    4072.809     1245     991.3       49    SwPowerCap   |====================            |
    4123.916     1245     991.3       49    SwPowerCap   |====================            |
    4174.844     1237     989.9       49    SwPowerCap   |====================            |
    4225.882     1237     989.9       49    SwPowerCap   |====================            |
    4276.791     1245     990.4       49    SwPowerCap   |====================            |
    4327.776     1245     990.4       49    SwPowerCap   |====================            |
    4378.552     1252     991.2       49    SwPowerCap   |====================            |
    4429.395     1252     991.2       49    SwPowerCap   |====================            |
    4480.208     1245     991.2       49    SwPowerCap   |====================            |
    4531.111     1245     991.2       49    SwPowerCap   |====================            |
    4582.018     1305     992.4       49    SwPowerCap   |=====================           |
    4632.896     1305     992.4       49    SwPowerCap   |=====================           |
    4683.773     1275     992.3       49    SwPowerCap   |=====================           |
    4734.639     1275     992.3       49    SwPowerCap   |=====================           |
    4785.493     1305     992.6       49    SwPowerCap   |=====================           |
    4836.303     1305     992.6       49    SwPowerCap   |=====================           |
    4887.057     1275     992.1       49    SwPowerCap   |=====================           |
    4937.823     1275     992.1       49    SwPowerCap   |=====================           |
    4988.581     1305     991.7       49    SwPowerCap   |=====================           |
Average Runtime: 6052.01 us
Average Throughput: 1453.42 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 5054.040 ms (100 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5029 J (avg 995.1 W over window)
SM Clock: avg 1381.7 MHz sd 121.0 MHz min 1327 MHz max 1965 MHz
Power: avg 911.3 W min 252.343 W max 1009.06 W
Temp: avg 53.2 C min 37 C max 55 C
Throttle: SwPowerCap

Trace (100 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.295     1965     252.3       37          none   |================================|
      51.739     1965     252.3       37          none   |================================|
     101.893     1965     326.4       46          none   |================================|
     152.224     1965     326.4       46          none   |================================|
     202.802     1327     388.1       47    SwPowerCap   |======================          |
     253.271     1327     388.1       47    SwPowerCap   |======================          |
     303.585     1447     467.2       49    SwPowerCap   |========================        |
     354.027     1447     467.2       49    SwPowerCap   |========================        |
     404.563     1417     551.7       50    SwPowerCap   |=======================         |
     455.125     1417     551.7       50    SwPowerCap   |=======================         |
     505.559     1365     624.2       50    SwPowerCap   |======================          |
     556.017     1365     624.2       50    SwPowerCap   |======================          |
     606.473     1350     695.9       51    SwPowerCap   |======================          |
     656.829     1350     695.9       51    SwPowerCap   |======================          |
     707.077     1350     778.3       51    SwPowerCap   |======================          |
     757.853     1350     778.3       51    SwPowerCap   |======================          |
     808.244     1365     851.2       51    SwPowerCap   |======================          |
     858.684     1365     851.2       51    SwPowerCap   |======================          |
     909.035     1380     927.5       52    SwPowerCap   |======================          |
     959.751     1380     927.5       52    SwPowerCap   |======================          |
    1009.918     1365    1000.5       52    SwPowerCap   |======================          |
    1060.802     1365    1000.5       52    SwPowerCap   |======================          |
    1110.944     1372    1009.1       53    SwPowerCap   |======================          |
    1161.597     1372    1009.1       53    SwPowerCap   |======================          |
    1212.000     1327     999.9       53    SwPowerCap   |======================          |
    1262.769     1327     999.9       53    SwPowerCap   |======================          |
    1313.114     1402     997.4       53    SwPowerCap   |=======================         |
    1363.942     1402     997.4       53    SwPowerCap   |=======================         |
    1414.289     1365     992.6       53    SwPowerCap   |======================          |
    1464.988     1365     992.6       53    SwPowerCap   |======================          |
    1515.510     1350     991.3       53    SwPowerCap   |======================          |
    1565.902     1350     991.3       53    SwPowerCap   |======================          |
    1616.031     1372     995.3       54    SwPowerCap   |======================          |
    1666.919     1372     995.3       54    SwPowerCap   |======================          |
    1717.576     1357     995.1       54    SwPowerCap   |======================          |
    1768.131     1357     995.1       54    SwPowerCap   |======================          |
    1818.610     1365     995.4       54    SwPowerCap   |======================          |
    1869.493     1365     995.4       54    SwPowerCap   |======================          |
    1919.997     1342     994.3       54    SwPowerCap   |======================          |
    1970.828     1342     994.3       54    SwPowerCap   |======================          |
    2020.976     1342     994.1       54    SwPowerCap   |======================          |
    2071.042     1342     994.1       54    SwPowerCap   |======================          |
    2122.007     1342     991.7       54    SwPowerCap   |======================          |
    2172.532     1342     991.7       54    SwPowerCap   |======================          |
    2222.692     1342     992.3       54    SwPowerCap   |======================          |
    2273.303     1342     992.3       54    SwPowerCap   |======================          |
    2323.614     1342     990.5       54    SwPowerCap   |======================          |
    2374.669     1380     990.5       54    SwPowerCap   |======================          |
    2425.001     1380     991.5       54    SwPowerCap   |======================          |
    2475.196     1372     991.5       54    SwPowerCap   |======================          |
    2525.626     1372     992.4       54    SwPowerCap   |======================          |
    2576.028     1365     992.4       54    SwPowerCap   |======================          |
    2627.016     1365     989.9       54    SwPowerCap   |======================          |
    2677.586     1342     990.0       55    SwPowerCap   |======================          |
    2727.964     1342     990.0       55    SwPowerCap   |======================          |
    2779.034     1380     990.0       54    SwPowerCap   |======================          |
    2829.584     1380     990.0       54    SwPowerCap   |======================          |
    2880.506     1365     989.8       55    SwPowerCap   |======================          |
    2931.034     1365     989.8       55    SwPowerCap   |======================          |
    2981.922     1342     989.0       55    SwPowerCap   |======================          |
    3032.508     1342     989.0       55    SwPowerCap   |======================          |
    3082.603     1342     989.5       55    SwPowerCap   |======================          |
    3133.489     1342     989.5       55    SwPowerCap   |======================          |
    3183.819     1342     989.2       55    SwPowerCap   |======================          |
    3234.256     1342     989.2       55    SwPowerCap   |======================          |
    3285.028     1342     990.1       55    SwPowerCap   |======================          |
    3335.620     1342     990.1       55    SwPowerCap   |======================          |
    3387.469     1342     990.4       55    SwPowerCap   |======================          |
    3438.661     1342     990.4       55    SwPowerCap   |======================          |
    3489.543     1342     990.7       55    SwPowerCap   |======================          |
    3539.919     1342     990.7       55    SwPowerCap   |======================          |
    3590.911     1342     990.7       55    SwPowerCap   |======================          |
    3641.212     1342     990.7       55    SwPowerCap   |======================          |
    3691.379     1342     990.7       55    SwPowerCap   |======================          |
    3741.641     1342     990.7       55    SwPowerCap   |======================          |
    3791.983     1342     990.6       55    SwPowerCap   |======================          |
    3842.336     1342     990.6       55    SwPowerCap   |======================          |
    3892.762     1342     990.6       55    SwPowerCap   |======================          |
    3943.629     1342     990.6       55    SwPowerCap   |======================          |
    3994.687     1350     991.2       55    SwPowerCap   |======================          |
    4045.272     1350     991.2       55    SwPowerCap   |======================          |
    4095.417     1342     990.9       55    SwPowerCap   |======================          |
    4145.788     1342     990.9       55    SwPowerCap   |======================          |
    4196.414     1342     992.0       55    SwPowerCap   |======================          |
    4247.450     1342     992.0       55    SwPowerCap   |======================          |
    4297.530     1372     992.0       55    SwPowerCap   |======================          |
    4347.958     1372     992.0       55    SwPowerCap   |======================          |
    4398.136     1372     991.9       55    SwPowerCap   |======================          |
    4448.297     1372     991.9       55    SwPowerCap   |======================          |
    4499.221     1342     991.6       55    SwPowerCap   |======================          |
    4549.506     1342     991.6       55    SwPowerCap   |======================          |
    4600.050     1357     992.2       55    SwPowerCap   |======================          |
    4650.208     1357     992.2       55    SwPowerCap   |======================          |
    4700.599     1372     992.6       55    SwPowerCap   |======================          |
    4750.936     1372     992.6       55    SwPowerCap   |======================          |
    4801.628     1342     992.4       55    SwPowerCap   |======================          |
    4851.959     1342     992.4       55    SwPowerCap   |======================          |
    4902.613     1342     992.1       55    SwPowerCap   |======================          |
    4953.058     1342     992.1       55    SwPowerCap   |======================          |
    5003.441     1365     992.2       55    SwPowerCap   |======================          |
Average Runtime: 6063.47 us
Average Throughput: 1450.67 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 4996.749 ms (98 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4955 J (avg 991.7 W over window)
SM Clock: avg 1395.4 MHz sd 102.0 MHz min 1320 MHz max 1965 MHz
Power: avg 910.5 W min 247.032 W max 1011.36 W
Temp: avg 48.7 C min 34 C max 51 C
Throttle: SwPowerCap

Trace (98 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.136     1965     247.0       34          none   |================================|
      51.920     1965     276.9       40          none   |================================|
     102.779     1965     276.9       40          none   |================================|
     153.470     1402     361.3       43    SwPowerCap   |=======================         |
     204.314     1402     361.3       43    SwPowerCap   |=======================         |
     255.147     1410     444.8       45    SwPowerCap   |=======================         |
     306.020     1410     444.8       45    SwPowerCap   |=======================         |
     356.872     1410     521.4       46    SwPowerCap   |=======================         |
     408.734     1410     521.4       46    SwPowerCap   |=======================         |
     461.725     1395     591.4       47    SwPowerCap   |=======================         |
     512.650     1395     591.4       47    SwPowerCap   |=======================         |
     563.615     1320     670.3       47    SwPowerCap   |=====================           |
     614.520     1320     670.3       47    SwPowerCap   |=====================           |
     665.436     1372     741.9       47    SwPowerCap   |======================          |
     716.376     1372     741.9       47    SwPowerCap   |======================          |
     767.275     1372     817.6       48    SwPowerCap   |======================          |
     818.086     1372     817.6       48    SwPowerCap   |======================          |
     868.963     1380     878.7       48    SwPowerCap   |======================          |
     919.804     1380     878.7       48    SwPowerCap   |======================          |
     970.667     1387     965.8       48    SwPowerCap   |=======================         |
    1021.552     1387     965.8       48    SwPowerCap   |=======================         |
    1072.407     1380    1011.4       48    SwPowerCap   |======================          |
    1123.408     1380    1011.4       48    SwPowerCap   |======================          |
    1176.325     1372    1002.1       49    SwPowerCap   |======================          |
    1227.297     1372    1002.1       49    SwPowerCap   |======================          |
    1278.224     1380     997.6       48    SwPowerCap   |======================          |
    1329.177     1380     997.6       48    SwPowerCap   |======================          |
    1380.154     1372     993.7       49    SwPowerCap   |======================          |
    1431.127     1372     993.7       49    SwPowerCap   |======================          |
    1482.042     1380     987.8       49    SwPowerCap   |======================          |
    1532.079     1380     987.8       49    SwPowerCap   |======================          |
    1583.020     1372     989.2       49    SwPowerCap   |======================          |
    1633.969     1372     989.2       49    SwPowerCap   |======================          |
    1684.915     1372     992.1       49    SwPowerCap   |======================          |
    1735.881     1372     992.1       49    SwPowerCap   |======================          |
    1786.832     1372     991.4       49    SwPowerCap   |======================          |
    1837.713     1372     991.4       49    SwPowerCap   |======================          |
    1888.708     1372     991.5       49    SwPowerCap   |======================          |
    1939.567     1372     991.5       49    SwPowerCap   |======================          |
    1990.498     1380     990.6       49    SwPowerCap   |======================          |
    2041.416     1380     990.6       49    SwPowerCap   |======================          |
    2092.303     1387     988.8       49    SwPowerCap   |=======================         |
    2143.230     1387     988.8       49    SwPowerCap   |=======================         |
    2194.071     1387     989.7       49    SwPowerCap   |=======================         |
    2245.007     1372     990.1       49    SwPowerCap   |======================          |
    2295.880     1372     990.1       49    SwPowerCap   |======================          |
    2346.834     1372     990.5       49    SwPowerCap   |======================          |
    2397.802     1372     990.5       49    SwPowerCap   |======================          |
    2449.709     1372     990.5       49    SwPowerCap   |======================          |
    2500.744     1372     990.5       49    SwPowerCap   |======================          |
    2551.725     1380     989.9       49    SwPowerCap   |======================          |
    2602.763     1380     989.9       49    SwPowerCap   |======================          |
    2653.538     1380     991.6       50    SwPowerCap   |======================          |
    2704.499     1380     991.6       50    SwPowerCap   |======================          |
    2755.210     1380     991.4       50    SwPowerCap   |======================          |
    2806.231     1380     991.4       50    SwPowerCap   |======================          |
    2857.070     1372     991.2       50    SwPowerCap   |======================          |
    2908.135     1372     991.2       50    SwPowerCap   |======================          |
    2958.944     1372     991.5       50    SwPowerCap   |======================          |
    3008.996     1372     991.5       50    SwPowerCap   |======================          |
    3059.778     1387     992.4       50    SwPowerCap   |=======================         |
    3110.789     1387     992.4       50    SwPowerCap   |=======================         |
    3163.581     1380     991.1       50    SwPowerCap   |======================          |
    3215.468     1380     991.1       50    SwPowerCap   |======================          |
    3266.178     1395     994.0       50    SwPowerCap   |=======================         |
    3317.211     1395     994.0       50    SwPowerCap   |=======================         |
    3367.910     1372     993.7       50    SwPowerCap   |======================          |
    3418.903     1372     993.7       50    SwPowerCap   |======================          |
    3469.736     1372     993.1       50    SwPowerCap   |======================          |
    3520.711     1372     993.1       50    SwPowerCap   |======================          |
    3571.614     1372     993.3       50    SwPowerCap   |======================          |
    3622.597     1372     993.3       50    SwPowerCap   |======================          |
    3673.491     1372     991.8       50    SwPowerCap   |======================          |
    3724.359     1372     991.8       50    SwPowerCap   |======================          |
    3775.309     1372     992.6       50    SwPowerCap   |======================          |
    3826.144     1372     992.6       50    SwPowerCap   |======================          |
    3877.035     1372     993.3       50    SwPowerCap   |======================          |
    3927.849     1372     993.3       50    SwPowerCap   |======================          |
    3978.722     1372     994.4       50    SwPowerCap   |======================          |
    4029.604     1372     994.4       50    SwPowerCap   |======================          |
    4080.486     1372     994.9       50    SwPowerCap   |======================          |
    4131.428     1372     994.9       50    SwPowerCap   |======================          |
    4182.200     1372     995.0       50    SwPowerCap   |======================          |
    4233.130     1372     995.0       50    SwPowerCap   |======================          |
    4284.018     1387     992.4       50    SwPowerCap   |=======================         |
    4334.910     1387     992.4       50    SwPowerCap   |=======================         |
    4385.814     1372     992.1       50    SwPowerCap   |======================          |
    4436.675     1372     992.1       50    SwPowerCap   |======================          |
    4487.572     1380     992.2       50    SwPowerCap   |======================          |
    4538.527     1380     992.2       50    SwPowerCap   |======================          |
    4589.462     1372     992.6       50    SwPowerCap   |======================          |
    4640.356     1372     992.6       50    SwPowerCap   |======================          |
    4691.306     1372     992.6       50    SwPowerCap   |======================          |
    4742.158     1372     992.6       50    SwPowerCap   |======================          |
    4793.101     1372     992.0       50    SwPowerCap   |======================          |
    4843.911     1372     992.0       50    SwPowerCap   |======================          |
    4894.870     1395     991.9       51    SwPowerCap   |=======================         |
    4945.713     1372     991.9       51    SwPowerCap   |======================          |
Average Runtime: 5995.97 us
Average Throughput: 1467 TFLOP/s
```

</details>

### 32768x32768x32768

<details>
<summary>10 runs</summary>

```
Shape: 32768 * 32768 * 32768
Die SMs: 76 / 72, task rows: 33 / 31
Allocated device memory
Initialized device memory
cuBLASLt M 16896 SMs 76: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 15872 SMs 72: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4194.958 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4135 J (avg 985.7 W over window)
SM Clock: avg 1346.4 MHz sd 141.8 MHz min 1260 MHz max 1965 MHz
Power: avg 894.3 W min 257.221 W max 1012.06 W
Temp: avg 53.5 C min 40 C max 55 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.250     1965     257.2       40          none   |================================|
      51.652     1965     257.2       40          none   |================================|
     102.038     1965     342.3       48          none   |================================|
     152.518     1965     342.3       48          none   |================================|
     203.173     1312     419.6       49    SwPowerCap   |=====================           |
     253.845     1312     419.6       49    SwPowerCap   |=====================           |
     304.448     1327     482.6       50    SwPowerCap   |======================          |
     354.585     1327     482.6       50    SwPowerCap   |======================          |
     404.739     1320     571.1       51    SwPowerCap   |=====================           |
     455.037     1320     571.1       51    SwPowerCap   |=====================           |
     505.536     1357     636.4       52    SwPowerCap   |======================          |
     555.912     1357     636.4       52    SwPowerCap   |======================          |
     606.369     1327     717.7       52    SwPowerCap   |======================          |
     657.306     1327     717.7       52    SwPowerCap   |======================          |
     708.076     1260     792.1       53    SwPowerCap   |=====================           |
     758.478     1260     792.1       53    SwPowerCap   |=====================           |
     809.024     1297     853.1       53    SwPowerCap   |=====================           |
     859.656     1297     853.1       53    SwPowerCap   |=====================           |
     909.896     1327     940.6       53    SwPowerCap   |======================          |
     960.579     1327     940.6       53    SwPowerCap   |======================          |
    1010.824     1290    1012.1       54    SwPowerCap   |=====================           |
    1061.411     1290    1012.1       54    SwPowerCap   |=====================           |
    1112.093     1260    1005.9       54    SwPowerCap   |=====================           |
    1162.516     1260    1005.9       54    SwPowerCap   |=====================           |
    1213.103     1327     997.5       54    SwPowerCap   |======================          |
    1263.811     1327     997.5       54    SwPowerCap   |======================          |
    1313.934     1327     995.1       54    SwPowerCap   |======================          |
    1364.730     1327     995.1       54    SwPowerCap   |======================          |
    1414.992     1320     991.6       54    SwPowerCap   |=====================           |
    1465.558     1320     991.6       54    SwPowerCap   |=====================           |
    1516.322     1260     985.4       54    SwPowerCap   |=====================           |
    1566.798     1260     985.4       54    SwPowerCap   |=====================           |
    1617.333     1342     989.3       54    SwPowerCap   |======================          |
    1667.754     1342     989.3       54    SwPowerCap   |======================          |
    1718.394     1320     986.8       55    SwPowerCap   |=====================           |
    1769.313     1320     986.8       55    SwPowerCap   |=====================           |
    1819.494     1335     985.1       54    SwPowerCap   |======================          |
    1870.297     1335     985.1       54    SwPowerCap   |======================          |
    1920.638     1312     987.0       55    SwPowerCap   |=====================           |
    1971.324     1312     987.0       55    SwPowerCap   |=====================           |
    2022.833     1350     982.9       54    SwPowerCap   |======================          |
    2073.375     1350     982.9       54    SwPowerCap   |======================          |
    2123.619     1290     982.3       55    SwPowerCap   |=====================           |
    2174.207     1290     982.3       55    SwPowerCap   |=====================           |
    2224.609     1327     986.1       55    SwPowerCap   |======================          |
    2275.142     1327     986.1       55    SwPowerCap   |======================          |
    2325.566     1327     983.6       55    SwPowerCap   |======================          |
    2375.996     1327     983.6       55    SwPowerCap   |======================          |
    2426.329     1320     982.3       54    SwPowerCap   |=====================           |
    2476.402     1320     982.3       54    SwPowerCap   |=====================           |
    2526.686     1327     984.5       55    SwPowerCap   |======================          |
    2577.183     1327     984.5       55    SwPowerCap   |======================          |
    2627.467     1320     985.7       55    SwPowerCap   |=====================           |
    2678.192     1320     985.7       55    SwPowerCap   |=====================           |
    2728.882     1327     987.2       55    SwPowerCap   |======================          |
    2779.830     1327     987.2       55    SwPowerCap   |======================          |
    2829.954     1342     984.9       54    SwPowerCap   |======================          |
    2880.479     1342     984.9       54    SwPowerCap   |======================          |
    2931.620     1290     983.8       55    SwPowerCap   |=====================           |
    2982.103     1290     983.8       55    SwPowerCap   |=====================           |
    3032.235     1320     984.1       55    SwPowerCap   |=====================           |
    3083.181     1320     984.1       55    SwPowerCap   |=====================           |
    3133.452     1357     984.2       55    SwPowerCap   |======================          |
    3184.087     1357     984.2       55    SwPowerCap   |======================          |
    3234.480     1327     983.7       55    SwPowerCap   |======================          |
    3284.831     1327     983.7       55    SwPowerCap   |======================          |
    3335.153     1335     982.2       54    SwPowerCap   |======================          |
    3385.782     1335     982.2       54    SwPowerCap   |======================          |
    3436.147     1335     985.4       55    SwPowerCap   |======================          |
    3487.045     1335     985.4       55    SwPowerCap   |======================          |
    3537.867     1350     985.6       55    SwPowerCap   |======================          |
    3588.306     1350     985.6       55    SwPowerCap   |======================          |
    3638.395     1290     984.5       55    SwPowerCap   |=====================           |
    3688.684     1290     984.5       55    SwPowerCap   |=====================           |
    3738.978     1320     985.9       55    SwPowerCap   |=====================           |
    3789.583     1320     985.9       55    SwPowerCap   |=====================           |
    3840.011     1260     985.8       55    SwPowerCap   |=====================           |
    3890.912     1260     985.8       55    SwPowerCap   |=====================           |
    3941.212     1260     985.4       55    SwPowerCap   |=====================           |
    3992.238     1260     985.4       55    SwPowerCap   |=====================           |
    4042.991     1260     984.9       55    SwPowerCap   |=====================           |
    4093.372     1320     984.2       55    SwPowerCap   |=====================           |
    4144.374     1320     984.2       55    SwPowerCap   |=====================           |
Average Runtime: 50609.8 us
Average Throughput: 1390.42 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
cuBLASLt M 15360 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 17408 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 4167.271 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4137 J (avg 992.8 W over window)
SM Clock: avg 1326.5 MHz sd 146.7 MHz min 1237 MHz max 1965 MHz
Power: avg 895.1 W min 259.729 W max 1003.89 W
Temp: avg 63.5 C min 50 C max 65 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.194     1965     259.7       50          none   |================================|
      51.824     1965     259.7       50          none   |================================|
     102.609     1965     332.8       55          none   |================================|
     153.477     1965     332.8       55          none   |================================|
     204.303     1290     413.7       60    SwPowerCap   |=====================           |
     255.098     1290     413.7       60    SwPowerCap   |=====================           |
     305.920     1365     493.7       61    SwPowerCap   |======================          |
     356.747     1365     493.7       61    SwPowerCap   |======================          |
     407.553     1342     568.7       62    SwPowerCap   |======================          |
     458.355     1342     568.7       62    SwPowerCap   |======================          |
     509.175     1237     633.6       62    SwPowerCap   |====================            |
     559.964     1237     633.6       62    SwPowerCap   |====================            |
     610.730     1260     711.8       62    SwPowerCap   |=====================           |
     661.472     1260     711.8       62    SwPowerCap   |=====================           |
     712.283     1297     784.6       63    SwPowerCap   |=====================           |
     763.193     1297     784.6       63    SwPowerCap   |=====================           |
     813.977     1282     856.9       63    SwPowerCap   |=====================           |
     864.814     1282     856.9       63    SwPowerCap   |=====================           |
     915.567     1312     933.9       64    SwPowerCap   |=====================           |
     966.354     1312     933.9       64    SwPowerCap   |=====================           |
    1017.064     1290     992.9       63    SwPowerCap   |=====================           |
    1067.879     1290     992.9       63    SwPowerCap   |=====================           |
    1118.561     1290    1003.9       63    SwPowerCap   |=====================           |
    1169.458     1290    1003.9       63    SwPowerCap   |=====================           |
    1220.105     1305     999.2       64    SwPowerCap   |=====================           |
    1271.076     1305     999.2       64    SwPowerCap   |=====================           |
    1321.732     1290     993.7       64    SwPowerCap   |=====================           |
    1372.703     1290     993.7       64    SwPowerCap   |=====================           |
    1423.382     1320     987.7       64    SwPowerCap   |=====================           |
    1474.354     1320     987.7       64    SwPowerCap   |=====================           |
    1525.031     1297     988.1       64    SwPowerCap   |=====================           |
    1575.930     1297     988.1       64    SwPowerCap   |=====================           |
    1626.611     1290     991.9       64    SwPowerCap   |=====================           |
    1677.418     1290     991.9       64    SwPowerCap   |=====================           |
    1728.110     1282     990.5       64    SwPowerCap   |=====================           |
    1778.991     1282     990.5       64    SwPowerCap   |=====================           |
    1829.755     1275     992.3       64    SwPowerCap   |=====================           |
    1880.494     1275     992.3       64    SwPowerCap   |=====================           |
    1931.301     1282     988.9       64    SwPowerCap   |=====================           |
    1981.981     1260     988.9       64    SwPowerCap   |=====================           |
    2032.801     1260     988.7       64    SwPowerCap   |=====================           |
    2083.561     1290     988.7       64    SwPowerCap   |=====================           |
    2134.380     1290     991.2       64    SwPowerCap   |=====================           |
    2185.188     1297     992.7       65    SwPowerCap   |=====================           |
    2235.996     1297     992.7       65    SwPowerCap   |=====================           |
    2286.828     1297     993.7       65    SwPowerCap   |=====================           |
    2337.671     1297     993.7       65    SwPowerCap   |=====================           |
    2388.472     1282     991.9       65    SwPowerCap   |=====================           |
    2439.271     1282     991.9       65    SwPowerCap   |=====================           |
    2490.086     1290     990.0       65    SwPowerCap   |=====================           |
    2540.816     1290     990.0       65    SwPowerCap   |=====================           |
    2591.610     1282     990.3       65    SwPowerCap   |=====================           |
    2642.296     1282     990.3       65    SwPowerCap   |=====================           |
    2693.112     1237     991.3       65    SwPowerCap   |====================            |
    2743.882     1237     991.3       65    SwPowerCap   |====================            |
    2794.816     1290     989.9       65    SwPowerCap   |=====================           |
    2845.665     1290     989.9       65    SwPowerCap   |=====================           |
    2896.420     1312     989.9       65    SwPowerCap   |=====================           |
    2947.226     1312     989.9       65    SwPowerCap   |=====================           |
    2997.930     1290     990.4       65    SwPowerCap   |=====================           |
    3048.807     1290     990.4       65    SwPowerCap   |=====================           |
    3099.612     1237     989.6       65    SwPowerCap   |====================            |
    3150.440     1237     989.6       65    SwPowerCap   |====================            |
    3201.239     1297     988.2       65    SwPowerCap   |=====================           |
    3252.056     1297     988.2       65    SwPowerCap   |=====================           |
    3302.853     1312     987.5       65    SwPowerCap   |=====================           |
    3353.670     1312     987.5       65    SwPowerCap   |=====================           |
    3404.490     1290     986.9       65    SwPowerCap   |=====================           |
    3455.310     1290     986.9       65    SwPowerCap   |=====================           |
    3506.123     1320     987.7       65    SwPowerCap   |=====================           |
    3556.985     1320     987.7       65    SwPowerCap   |=====================           |
    3607.912     1320     987.0       65    SwPowerCap   |=====================           |
    3658.608     1320     987.0       65    SwPowerCap   |=====================           |
    3709.475     1305     987.3       65    SwPowerCap   |=====================           |
    3761.267     1305     987.3       65    SwPowerCap   |=====================           |
    3811.955     1312     989.1       65    SwPowerCap   |=====================           |
    3862.820     1312     989.1       65    SwPowerCap   |=====================           |
    3913.620     1312     988.6       65    SwPowerCap   |=====================           |
    3964.412     1312     988.6       65    SwPowerCap   |=====================           |
    4015.181     1320     987.7       65    SwPowerCap   |=====================           |
    4065.987     1320     987.7       65    SwPowerCap   |=====================           |
    4116.678     1282     989.0       65    SwPowerCap   |=====================           |
Average Runtime: 49709.4 us
Average Throughput: 1415.6 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
cuBLASLt M 15360 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 17408 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 4078.352 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4046 J (avg 992.1 W over window)
SM Clock: avg 1297.5 MHz sd 139.6 MHz min 1170 MHz max 1965 MHz
Power: avg 888.3 W min 256.276 W max 1012.14 W
Temp: avg 57.7 C min 44 C max 60 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.143     1965     256.3       44          none   |================================|
      51.944     1965     261.9       44          none   |================================|
     102.871     1965     261.9       44          none   |================================|
     153.848     1192     348.4       52    SwPowerCap   |===================             |
     204.875     1192     348.4       52    SwPowerCap   |===================             |
     255.744     1200     418.3       54    SwPowerCap   |====================            |
     306.679     1200     418.3       54    SwPowerCap   |====================            |
     357.668     1305     506.5       56    SwPowerCap   |=====================           |
     408.684     1305     506.5       56    SwPowerCap   |=====================           |
     459.576     1387     584.9       56    SwPowerCap   |=======================         |
     510.373     1342     584.9       56    SwPowerCap   |======================          |
     561.349     1342     662.8       58    SwPowerCap   |======================          |
     612.236     1222     715.7       58    SwPowerCap   |====================            |
     663.137     1222     715.7       57    SwPowerCap   |====================            |
     713.933     1215     784.5       57    SwPowerCap   |====================            |
     765.019     1215     784.5       57    SwPowerCap   |====================            |
     815.918     1275     867.5       57    SwPowerCap   |=====================           |
     866.980     1275     867.5       57    SwPowerCap   |=====================           |
     917.845     1335     942.4       58    SwPowerCap   |======================          |
     968.022     1335     942.4       58    SwPowerCap   |======================          |
    1018.842     1305    1012.1       57    SwPowerCap   |=====================           |
    1068.978     1305    1012.1       57    SwPowerCap   |=====================           |
    1119.767     1237     995.7       57    SwPowerCap   |====================            |
    1170.885     1237     995.7       57    SwPowerCap   |====================            |
    1221.687     1260     993.2       57    SwPowerCap   |=====================           |
    1272.789     1260     993.2       57    SwPowerCap   |=====================           |
    1323.509     1267     989.6       58    SwPowerCap   |=====================           |
    1373.594     1267     989.6       58    SwPowerCap   |=====================           |
    1424.295     1305     986.1       58    SwPowerCap   |=====================           |
    1475.140     1305     986.1       58    SwPowerCap   |=====================           |
    1525.778     1297     978.3       58    SwPowerCap   |=====================           |
    1576.778     1297     978.3       58    SwPowerCap   |=====================           |
    1627.521     1305     984.2       58    SwPowerCap   |=====================           |
    1678.458     1305     984.2       58    SwPowerCap   |=====================           |
    1729.191     1260     989.6       59    SwPowerCap   |=====================           |
    1780.055     1260     989.6       59    SwPowerCap   |=====================           |
    1830.789     1305     988.6       59    SwPowerCap   |=====================           |
    1881.788     1305     988.6       59    SwPowerCap   |=====================           |
    1932.534     1290     984.5       59    SwPowerCap   |=====================           |
    1983.573     1290     984.5       59    SwPowerCap   |=====================           |
    2034.329     1245     984.3       59    SwPowerCap   |====================            |
    2085.331     1245     984.3       59    SwPowerCap   |====================            |
    2136.062     1357     986.3       59    SwPowerCap   |======================          |
    2187.118     1357     986.3       59    SwPowerCap   |======================          |
    2237.836     1185     993.5       60    SwPowerCap   |===================             |
    2288.915     1185     993.5       60    SwPowerCap   |===================             |
    2339.582     1245     991.6       59    SwPowerCap   |====================            |
    2390.690     1245     991.6       59    SwPowerCap   |====================            |
    2441.368     1237     991.0       59    SwPowerCap   |====================            |
    2492.342     1237     991.0       59    SwPowerCap   |====================            |
    2543.120     1237     989.8       59    SwPowerCap   |====================            |
    2594.000     1237     989.8       59    SwPowerCap   |====================            |
    2644.878     1290     989.6       59    SwPowerCap   |=====================           |
    2704.737     1290     989.6       59    SwPowerCap   |=====================           |
    2755.717     1305     987.3       59    SwPowerCap   |=====================           |
    2806.515     1305     987.3       59    SwPowerCap   |=====================           |
    2857.377     1192     989.8       59    SwPowerCap   |===================             |
    2908.227     1192     989.8       59    SwPowerCap   |===================             |
    2959.159     1305     991.6       59    SwPowerCap   |=====================           |
    3010.034     1305     991.6       59    SwPowerCap   |=====================           |
    3060.962     1327     990.8       59    SwPowerCap   |======================          |
    3111.894     1237     990.8       59    SwPowerCap   |====================            |
    3162.809     1237     988.4       60    SwPowerCap   |====================            |
    3213.702     1312     988.4       60    SwPowerCap   |=====================           |
    3264.633     1312     980.6       59    SwPowerCap   |=====================           |
    3315.538     1267     985.2       60    SwPowerCap   |=====================           |
    3366.414     1267     985.2       60    SwPowerCap   |=====================           |
    3417.264     1237     984.2       60    SwPowerCap   |====================            |
    3468.047     1237     984.2       60    SwPowerCap   |====================            |
    3518.987     1267     983.1       60    SwPowerCap   |=====================           |
    3569.814     1267     983.1       60    SwPowerCap   |=====================           |
    3620.711     1312     983.1       60    SwPowerCap   |=====================           |
    3671.667     1312     983.1       60    SwPowerCap   |=====================           |
    3722.478     1237     983.1       60    SwPowerCap   |====================            |
    3773.263     1237     983.1       60    SwPowerCap   |====================            |
    3823.985     1320     982.3       59    SwPowerCap   |=====================           |
    3874.805     1320     982.3       59    SwPowerCap   |=====================           |
    3925.541     1305     982.9       59    SwPowerCap   |=====================           |
    3976.384     1305     982.9       59    SwPowerCap   |=====================           |
    4027.279     1170     984.7       59    SwPowerCap   |===================             |
Average Runtime: 49289.3 us
Average Throughput: 1427.67 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
cuBLASLt M 15360 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 17408 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 4230.953 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4194 J (avg 991.4 W over window)
SM Clock: avg 1231.8 MHz sd 169.3 MHz min 1140 MHz max 1965 MHz
Power: avg 900.4 W min 273.882 W max 1011.02 W
Temp: avg 59.2 C min 47 C max 61 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.179     1965     273.9       47          none   |================================|
      51.443     1965     273.9       47          none   |================================|
     102.540     1965     318.3       48          none   |================================|
     153.288     1965     318.3       48          none   |================================|
     204.383     1215     403.8       56    SwPowerCap   |====================            |
     255.162     1215     403.8       56    SwPowerCap   |====================            |
     306.226     1290     476.9       57    SwPowerCap   |=====================           |
     357.178     1297     476.9       57    SwPowerCap   |=====================           |
     408.247     1297     548.4       58    SwPowerCap   |=====================           |
     458.986     1320     548.4       58    SwPowerCap   |=====================           |
     509.977     1320     625.1       59    SwPowerCap   |=====================           |
     560.727     1140     697.3       59    SwPowerCap   |===================             |
     611.680     1140     697.3       59    SwPowerCap   |===================             |
     662.406     1155     766.5       58    SwPowerCap   |===================             |
     713.410     1155     766.5       58    SwPowerCap   |===================             |
     764.153     1170     838.3       59    SwPowerCap   |===================             |
     815.158     1170     838.3       59    SwPowerCap   |===================             |
     865.908     1170     911.6       59    SwPowerCap   |===================             |
     916.857     1170     911.6       59    SwPowerCap   |===================             |
     967.608     1185     996.5       60    SwPowerCap   |===================             |
    1018.641     1185     996.5       60    SwPowerCap   |===================             |
    1069.412     1177    1011.0       60    SwPowerCap   |===================             |
    1120.486     1177    1011.0       60    SwPowerCap   |===================             |
    1171.264     1230    1003.3       60    SwPowerCap   |====================            |
    1222.305     1230    1003.3       60    SwPowerCap   |====================            |
    1273.033     1170     999.6       60    SwPowerCap   |===================             |
    1323.127     1170     999.6       60    SwPowerCap   |===================             |
    1373.817     1170     996.8       60    SwPowerCap   |===================             |
    1424.744     1170     996.8       60    SwPowerCap   |===================             |
    1475.458     1170     991.6       60    SwPowerCap   |===================             |
    1526.436     1170     991.6       60    SwPowerCap   |===================             |
    1577.155     1230     991.0       60    SwPowerCap   |====================            |
    1628.041     1230     991.0       60    SwPowerCap   |====================            |
    1678.744     1170     993.3       60    SwPowerCap   |===================             |
    1729.682     1170     993.3       60    SwPowerCap   |===================             |
    1780.354     1170     994.9       60    SwPowerCap   |===================             |
    1831.243     1170     994.9       60    SwPowerCap   |===================             |
    1881.952     1237     990.8       60    SwPowerCap   |====================            |
    1932.832     1237     990.8       60    SwPowerCap   |====================            |
    1993.920     1207     991.0       60    SwPowerCap   |====================            |
    2044.693     1207     991.0       60    SwPowerCap   |====================            |
    2095.566     1185     991.3       60    SwPowerCap   |===================             |
    2147.425     1185     991.3       60    SwPowerCap   |===================             |
    2198.368     1170     990.5       60    SwPowerCap   |===================             |
    2249.276     1170     990.5       60    SwPowerCap   |===================             |
    2300.155     1207     990.8       60    SwPowerCap   |====================            |
    2350.217     1207     990.8       60    SwPowerCap   |====================            |
    2401.122     1237     989.0       60    SwPowerCap   |====================            |
    2451.985     1237     989.0       60    SwPowerCap   |====================            |
    2502.759     1237     989.7       60    SwPowerCap   |====================            |
    2553.610     1237     989.7       60    SwPowerCap   |====================            |
    2604.331     1222     990.7       60    SwPowerCap   |====================            |
    2655.192     1222     990.7       60    SwPowerCap   |====================            |
    2705.963     1200     991.9       60    SwPowerCap   |====================            |
    2756.818     1200     991.9       60    SwPowerCap   |====================            |
    2807.635     1177     991.3       60    SwPowerCap   |===================             |
    2858.466     1177     991.3       60    SwPowerCap   |===================             |
    2909.346     1147     995.1       59    SwPowerCap   |===================             |
    2960.122     1207     995.1       59    SwPowerCap   |====================            |
    3010.965     1207     995.7       60    SwPowerCap   |====================            |
    3061.757     1170     995.3       60    SwPowerCap   |===================             |
    3112.634     1170     995.3       60    SwPowerCap   |===================             |
    3163.468     1147     995.0       60    SwPowerCap   |===================             |
    3214.442     1147     995.0       60    SwPowerCap   |===================             |
    3265.275     1170     996.3       60    SwPowerCap   |===================             |
    3316.096     1170     996.3       60    SwPowerCap   |===================             |
    3367.030     1177     995.9       60    SwPowerCap   |===================             |
    3417.897     1177     995.9       60    SwPowerCap   |===================             |
    3468.719     1215     995.8       61    SwPowerCap   |====================            |
    3519.506     1215     995.8       61    SwPowerCap   |====================            |
    3570.356     1192     996.3       61    SwPowerCap   |===================             |
    3621.107     1192     996.3       61    SwPowerCap   |===================             |
    3671.935     1170     994.8       61    SwPowerCap   |===================             |
    3722.739     1170     994.8       61    SwPowerCap   |===================             |
    3773.463     1140     995.2       61    SwPowerCap   |===================             |
    3824.376     1140     995.2       61    SwPowerCap   |===================             |
    3875.109     1200     994.6       61    SwPowerCap   |====================            |
    3925.977     1200     994.6       61    SwPowerCap   |====================            |
    3976.651     1170     993.4       60    SwPowerCap   |===================             |
    4027.573     1170     993.4       60    SwPowerCap   |===================             |
    4078.307     1185     992.5       61    SwPowerCap   |===================             |
    4129.299     1185     992.5       61    SwPowerCap   |===================             |
    4179.992     1222     990.4       61    SwPowerCap   |====================            |
Average Runtime: 50953.6 us
Average Throughput: 1381.04 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
cuBLASLt M 15360 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 17408 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 4070.960 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4005 J (avg 984.0 W over window)
SM Clock: avg 1356.6 MHz sd 145.7 MHz min 1080 MHz max 1965 MHz
Power: avg 889.1 W min 266.207 W max 1001.89 W
Temp: avg 56.5 C min 43 C max 59 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.237     1965     266.2       43          none   |================================|
      52.139     1965     266.2       43          none   |================================|
     103.101     1965     329.1       53          none   |================================|
     153.937     1965     329.1       53          none   |================================|
     204.957     1275     398.8       52    SwPowerCap   |=====================           |
     255.799     1275     398.8       52    SwPowerCap   |=====================           |
     306.803     1342     477.2       54    SwPowerCap   |======================          |
     357.648     1342     477.2       54    SwPowerCap   |======================          |
     408.663     1365     537.9       55    SwPowerCap   |======================          |
     459.506     1365     537.9       55    SwPowerCap   |======================          |
     510.537     1387     634.1       56    SwPowerCap   |=======================         |
     561.382     1387     634.1       56    SwPowerCap   |=======================         |
     612.346     1080     708.5       55    SwPowerCap   |==================              |
     663.122     1320     708.5       55    SwPowerCap   |=====================           |
     714.078     1320     774.8       56    SwPowerCap   |=====================           |
     765.006     1395     774.8       56    SwPowerCap   |=======================         |
     815.975     1395     844.4       57    SwPowerCap   |=======================         |
     866.795     1380     921.4       56    SwPowerCap   |======================          |
     917.661     1380     921.4       56    SwPowerCap   |======================          |
     968.511     1245     975.6       56    SwPowerCap   |====================            |
    1019.457     1245     975.6       56    SwPowerCap   |====================            |
    1070.271     1380    1001.9       57    SwPowerCap   |======================          |
    1121.263     1380    1001.9       57    SwPowerCap   |======================          |
    1172.076     1320    1001.9       57    SwPowerCap   |=====================           |
    1222.999     1320    1001.9       57    SwPowerCap   |=====================           |
    1273.793     1305     999.2       56    SwPowerCap   |=====================           |
    1324.805     1305     999.2       56    SwPowerCap   |=====================           |
    1375.653     1357     993.8       57    SwPowerCap   |======================          |
    1426.652     1357     993.8       57    SwPowerCap   |======================          |
    1477.499     1305     985.1       56    SwPowerCap   |=====================           |
    1528.482     1305     985.1       56    SwPowerCap   |=====================           |
    1579.308     1305     979.3       57    SwPowerCap   |=====================           |
    1630.295     1305     979.3       57    SwPowerCap   |=====================           |
    1681.156     1327     987.0       57    SwPowerCap   |======================          |
    1732.237     1327     987.0       57    SwPowerCap   |======================          |
    1783.024     1350     989.4       57    SwPowerCap   |======================          |
    1833.912     1350     989.4       57    SwPowerCap   |======================          |
    1884.733     1305     982.2       57    SwPowerCap   |=====================           |
    1935.527     1305     982.2       57    SwPowerCap   |=====================           |
    1986.341     1297     985.6       57    SwPowerCap   |=====================           |
    2037.244     1297     985.6       57    SwPowerCap   |=====================           |
    2088.021     1327     980.6       57    SwPowerCap   |======================          |
    2138.966     1327     980.6       57    SwPowerCap   |======================          |
    2189.809     1327     980.7       57    SwPowerCap   |======================          |
    2240.740     1327     980.7       57    SwPowerCap   |======================          |
    2291.559     1297     979.8       57    SwPowerCap   |=====================           |
    2342.481     1297     979.8       57    SwPowerCap   |=====================           |
    2393.261     1320     981.0       57    SwPowerCap   |=====================           |
    2444.219     1320     981.0       57    SwPowerCap   |=====================           |
    2495.063     1342     981.1       57    SwPowerCap   |======================          |
    2546.083     1342     981.1       57    SwPowerCap   |======================          |
    2596.920     1327     981.1       57    SwPowerCap   |======================          |
    2647.882     1327     981.1       57    SwPowerCap   |======================          |
    2698.669     1297     980.5       57    SwPowerCap   |=====================           |
    2748.742     1297     980.5       57    SwPowerCap   |=====================           |
    2799.594     1342     981.1       58    SwPowerCap   |======================          |
    2850.532     1342     981.1       58    SwPowerCap   |======================          |
    2901.391     1350     985.0       58    SwPowerCap   |======================          |
    2952.199     1350     985.0       58    SwPowerCap   |======================          |
    3003.020     1305     986.5       58    SwPowerCap   |=====================           |
    3053.908     1305     986.5       58    SwPowerCap   |=====================           |
    3104.700     1305     985.0       58    SwPowerCap   |=====================           |
    3155.672     1305     985.0       58    SwPowerCap   |=====================           |
    3206.490     1342     984.1       58    SwPowerCap   |======================          |
    3257.409     1342     984.1       58    SwPowerCap   |======================          |
    3308.209     1342     986.8       59    SwPowerCap   |======================          |
    3359.071     1342     986.8       59    SwPowerCap   |======================          |
    3409.902     1357     988.4       59    SwPowerCap   |======================          |
    3460.712     1357     988.4       59    SwPowerCap   |======================          |
    3511.599     1335     990.5       59    SwPowerCap   |======================          |
    3562.388     1335     990.5       59    SwPowerCap   |======================          |
    3613.353     1342     992.3       59    SwPowerCap   |======================          |
    3664.165     1342     992.3       59    SwPowerCap   |======================          |
    3715.042     1327     994.0       58    SwPowerCap   |======================          |
    3765.953     1342     994.0       58    SwPowerCap   |======================          |
    3816.851     1342     993.7       58    SwPowerCap   |======================          |
    3867.662     1267     990.0       58    SwPowerCap   |=====================           |
    3918.482     1267     990.0       58    SwPowerCap   |=====================           |
    3969.264     1305     987.9       58    SwPowerCap   |=====================           |
    4020.140     1305     987.9       58    SwPowerCap   |=====================           |
Average Runtime: 48634.8 us
Average Throughput: 1446.88 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 16384 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4121.668 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4062 J (avg 985.6 W over window)
SM Clock: avg 1244.0 MHz sd 148.5 MHz min 1155 MHz max 1965 MHz
Power: avg 887.4 W min 253.288 W max 1000.99 W
Temp: avg 51.4 C min 37 C max 54 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.147     1965     253.3       37          none   |================================|
      51.779     1965     256.3       39          none   |================================|
     102.613     1965     256.3       39          none   |================================|
     153.620     1305     343.0       46    SwPowerCap   |=====================           |
     204.450     1305     343.0       46    SwPowerCap   |=====================           |
     255.516     1275     419.4       47    SwPowerCap   |=====================           |
     306.349     1275     419.4       47    SwPowerCap   |=====================           |
     357.377     1327     494.7       49    SwPowerCap   |======================          |
     408.204     1327     494.7       49    SwPowerCap   |======================          |
     459.224     1395     578.1       50    SwPowerCap   |=======================         |
     510.241     1395     578.1       50    SwPowerCap   |=======================         |
     561.223     1155     650.0       49    SwPowerCap   |===================             |
     612.078     1155     650.0       49    SwPowerCap   |===================             |
     663.085     1155     718.0       50    SwPowerCap   |===================             |
     713.931     1155     718.0       50    SwPowerCap   |===================             |
     764.927     1237     787.5       50    SwPowerCap   |====================            |
     815.767     1245     787.5       50    SwPowerCap   |====================            |
     866.701     1245     861.5       51    SwPowerCap   |====================            |
     917.552     1237     861.5       51    SwPowerCap   |====================            |
     968.424     1237     937.6       51    SwPowerCap   |====================            |
    1019.215     1200     996.4       51    SwPowerCap   |====================            |
    1070.150     1200     996.4       51    SwPowerCap   |====================            |
    1120.975     1215    1001.0       51    SwPowerCap   |====================            |
    1172.006     1215    1001.0       51    SwPowerCap   |====================            |
    1222.833     1207     995.2       52    SwPowerCap   |====================            |
    1273.855     1207     995.2       52    SwPowerCap   |====================            |
    1324.695     1162     992.6       52    SwPowerCap   |===================             |
    1375.688     1162     992.6       52    SwPowerCap   |===================             |
    1426.476     1237     984.8       52    SwPowerCap   |====================            |
    1477.479     1237     984.8       52    SwPowerCap   |====================            |
    1527.573     1200     984.7       52    SwPowerCap   |====================            |
    1578.564     1200     984.7       52    SwPowerCap   |====================            |
    1629.338     1170     988.7       52    SwPowerCap   |===================             |
    1680.367     1170     988.7       52    SwPowerCap   |===================             |
    1731.214     1207     992.2       52    SwPowerCap   |====================            |
    1782.193     1207     992.2       52    SwPowerCap   |====================            |
    1833.019     1207     990.5       52    SwPowerCap   |====================            |
    1883.860     1207     990.5       52    SwPowerCap   |====================            |
    1934.700     1237     990.6       53    SwPowerCap   |====================            |
    1985.636     1237     990.6       53    SwPowerCap   |====================            |
    2036.522     1200     989.6       53    SwPowerCap   |====================            |
    2087.477     1200     989.6       53    SwPowerCap   |====================            |
    2138.313     1207     987.0       53    SwPowerCap   |====================            |
    2189.315     1207     987.0       53    SwPowerCap   |====================            |
    2240.167     1207     987.6       53    SwPowerCap   |====================            |
    2291.074     1207     987.6       53    SwPowerCap   |====================            |
    2341.948     1192     987.1       53    SwPowerCap   |===================             |
    2392.820     1192     987.1       53    SwPowerCap   |===================             |
    2443.852     1215     988.2       53    SwPowerCap   |====================            |
    2494.672     1215     988.2       53    SwPowerCap   |====================            |
    2544.769     1207     989.7       53    SwPowerCap   |====================            |
    2595.655     1207     989.7       53    SwPowerCap   |====================            |
    2646.645     1230     990.4       53    SwPowerCap   |====================            |
    2697.485     1230     990.4       53    SwPowerCap   |====================            |
    2748.431     1230     989.9       53    SwPowerCap   |====================            |
    2799.272     1230     989.9       53    SwPowerCap   |====================            |
    2850.140     1207     991.6       53    SwPowerCap   |====================            |
    2900.985     1207     991.6       53    SwPowerCap   |====================            |
    2951.936     1207     991.1       53    SwPowerCap   |====================            |
    3002.764     1207     991.1       53    SwPowerCap   |====================            |
    3052.822     1207     993.0       53    SwPowerCap   |====================            |
    3103.607     1207     993.0       53    SwPowerCap   |====================            |
    3154.628     1200     992.6       53    SwPowerCap   |====================            |
    3205.443     1200     992.6       53    SwPowerCap   |====================            |
    3256.437     1192     993.1       53    SwPowerCap   |===================             |
    3307.268     1192     993.1       53    SwPowerCap   |===================             |
    3358.227     1237     993.7       53    SwPowerCap   |====================            |
    3409.061     1237     993.7       53    SwPowerCap   |====================            |
    3460.071     1200     993.3       53    SwPowerCap   |====================            |
    3510.991     1200     993.3       53    SwPowerCap   |====================            |
    3562.007     1245     993.5       53    SwPowerCap   |====================            |
    3612.845     1245     993.5       53    SwPowerCap   |====================            |
    3663.833     1200     992.6       53    SwPowerCap   |====================            |
    3714.709     1200     992.6       53    SwPowerCap   |====================            |
    3765.642     1170     993.1       54    SwPowerCap   |===================             |
    3816.473     1170     993.1       54    SwPowerCap   |===================             |
    3867.419     1170     993.2       53    SwPowerCap   |===================             |
    3918.266     1170     993.2       53    SwPowerCap   |===================             |
    3969.206     1170     993.4       53    SwPowerCap   |===================             |
    4020.020     1170     993.4       53    SwPowerCap   |===================             |
    4071.036     1170     993.4       53    SwPowerCap   |===================             |
Average Runtime: 49639.9 us
Average Throughput: 1417.58 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 76 / 72, task rows: 33 / 31
Allocated device memory
Initialized device memory
cuBLASLt M 16896 SMs 76: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 15872 SMs 72: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4071.467 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4038 J (avg 991.9 W over window)
SM Clock: avg 1374.5 MHz sd 102.3 MHz min 1282 MHz max 1965 MHz
Power: avg 892.5 W min 251.093 W max 1009.73 W
Temp: avg 50.6 C min 36 C max 52 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.174     1965     251.1       36          none   |================================|
      51.624     1830     287.3       45    SwPowerCap   |==============================  |
     102.649     1830     287.3       45    SwPowerCap   |==============================  |
     153.559     1372     369.8       47    SwPowerCap   |======================          |
     204.548     1372     369.8       47    SwPowerCap   |======================          |
     255.296     1395     449.6       48    SwPowerCap   |=======================         |
     306.304     1395     449.6       48    SwPowerCap   |=======================         |
     357.016     1372     527.1       48    SwPowerCap   |======================          |
     407.938     1372     527.1       48    SwPowerCap   |======================          |
     458.676     1387     607.4       49    SwPowerCap   |=======================         |
     509.722     1387     607.4       49    SwPowerCap   |=======================         |
     560.475     1282     681.7       49    SwPowerCap   |=====================           |
     611.532     1282     681.7       49    SwPowerCap   |=====================           |
     662.304     1282     750.5       49    SwPowerCap   |=====================           |
     713.307     1282     750.5       49    SwPowerCap   |=====================           |
     764.048     1320     820.0       50    SwPowerCap   |=====================           |
     815.088     1320     820.0       50    SwPowerCap   |=====================           |
     865.853     1350     893.3       50    SwPowerCap   |======================          |
     916.861     1350     893.3       50    SwPowerCap   |======================          |
     967.700     1357     966.2       50    SwPowerCap   |======================          |
    1018.674     1357     966.2       50    SwPowerCap   |======================          |
    1069.416     1372    1009.7       51    SwPowerCap   |======================          |
    1120.258     1372    1009.7       51    SwPowerCap   |======================          |
    1171.211     1342     998.2       51    SwPowerCap   |======================          |
    1222.077     1342     998.2       51    SwPowerCap   |======================          |
    1272.886     1372     992.6       51    SwPowerCap   |======================          |
    1323.789     1372     992.6       51    SwPowerCap   |======================          |
    1374.545     1372     987.5       51    SwPowerCap   |======================          |
    1425.471     1372     987.5       51    SwPowerCap   |======================          |
    1476.323     1372     984.2       51    SwPowerCap   |======================          |
    1527.203     1372     984.2       51    SwPowerCap   |======================          |
    1578.103     1357     981.0       51    SwPowerCap   |======================          |
    1628.983     1357     981.0       51    SwPowerCap   |======================          |
    1679.877     1357     983.7       51    SwPowerCap   |======================          |
    1730.808     1357     983.7       51    SwPowerCap   |======================          |
    1781.672     1357     988.3       51    SwPowerCap   |======================          |
    1832.551     1357     988.3       51    SwPowerCap   |======================          |
    1883.411     1372     989.1       51    SwPowerCap   |======================          |
    1934.334     1372     989.1       51    SwPowerCap   |======================          |
    1985.243     1357     990.3       51    SwPowerCap   |======================          |
    2036.106     1357     990.3       51    SwPowerCap   |======================          |
    2086.988     1380     990.2       51    SwPowerCap   |======================          |
    2137.892     1380     990.2       51    SwPowerCap   |======================          |
    2188.809     1357     988.2       51    SwPowerCap   |======================          |
    2239.680     1357     988.2       51    SwPowerCap   |======================          |
    2290.477     1342     987.8       51    SwPowerCap   |======================          |
    2341.415     1342     987.8       51    SwPowerCap   |======================          |
    2392.219     1357     988.1       52    SwPowerCap   |======================          |
    2443.117     1357     988.1       52    SwPowerCap   |======================          |
    2493.980     1387     989.5       52    SwPowerCap   |=======================         |
    2544.911     1327     989.5       52    SwPowerCap   |======================          |
    2595.796     1327     990.3       52    SwPowerCap   |======================          |
    2646.742     1342     991.1       52    SwPowerCap   |======================          |
    2697.632     1342     991.1       52    SwPowerCap   |======================          |
    2748.539     1327     992.0       52    SwPowerCap   |======================          |
    2799.412     1327     992.0       52    SwPowerCap   |======================          |
    2850.351     1357     991.8       52    SwPowerCap   |======================          |
    2901.238     1357     991.8       52    SwPowerCap   |======================          |
    2952.104     1342     992.0       52    SwPowerCap   |======================          |
    3003.011     1342     992.0       52    SwPowerCap   |======================          |
    3053.877     1342     991.0       52    SwPowerCap   |======================          |
    3104.781     1342     991.0       52    SwPowerCap   |======================          |
    3155.789     1372     992.5       52    SwPowerCap   |======================          |
    3206.663     1372     992.5       52    SwPowerCap   |======================          |
    3257.476     1380     993.9       52    SwPowerCap   |======================          |
    3308.341     1380     993.9       52    SwPowerCap   |======================          |
    3359.224     1365     993.5       52    SwPowerCap   |======================          |
    3410.016     1365     993.5       52    SwPowerCap   |======================          |
    3460.911     1342     990.8       52    SwPowerCap   |======================          |
    3511.744     1342     990.8       52    SwPowerCap   |======================          |
    3562.652     1350     989.6       52    SwPowerCap   |======================          |
    3613.537     1350     989.6       52    SwPowerCap   |======================          |
    3664.420     1350     991.2       52    SwPowerCap   |======================          |
    3715.341     1350     991.2       52    SwPowerCap   |======================          |
    3766.258     1350     990.1       52    SwPowerCap   |======================          |
    3817.233     1350     990.1       52    SwPowerCap   |======================          |
    3868.046     1357     989.6       51    SwPowerCap   |======================          |
    3918.993     1357     989.6       51    SwPowerCap   |======================          |
    3969.965     1387     986.9       52    SwPowerCap   |=======================         |
    4020.925     1387     986.9       52    SwPowerCap   |=======================         |
Average Runtime: 48843.1 us
Average Throughput: 1440.71 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
cuBLASLt M 15360 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 17408 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 4122.577 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4073 J (avg 988.0 W over window)
SM Clock: avg 1230.4 MHz sd 149.0 MHz min 1162 MHz max 1965 MHz
Power: avg 892.6 W min 250.84 W max 1012.17 W
Temp: avg 47.2 C min 34 C max 49 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.093     1965     250.8       34          none   |================================|
      51.335     1965     256.8       34          none   |================================|
     102.317     1965     256.8       34          none   |================================|
     153.085     1305     343.2       42    SwPowerCap   |=====================           |
     204.116     1305     343.2       42    SwPowerCap   |=====================           |
     254.861     1275     403.9       43    SwPowerCap   |=====================           |
     305.874     1335     403.9       43    SwPowerCap   |======================          |
     356.608     1335     495.0       44    SwPowerCap   |======================          |
     407.481     1207     557.1       46    SwPowerCap   |====================            |
     459.315     1207     557.1       46    SwPowerCap   |====================            |
     511.099     1267     650.3       46    SwPowerCap   |=====================           |
     561.931     1267     650.3       46    SwPowerCap   |=====================           |
     612.693     1185     717.7       46    SwPowerCap   |===================             |
     663.479     1185     717.7       46    SwPowerCap   |===================             |
     714.244     1185     792.2       46    SwPowerCap   |===================             |
     764.995     1185     792.2       46    SwPowerCap   |===================             |
     815.822     1237     853.1       47    SwPowerCap   |====================            |
     866.666     1237     853.1       47    SwPowerCap   |====================            |
     917.471     1170     940.6       47    SwPowerCap   |===================             |
     968.334     1170     940.6       47    SwPowerCap   |===================             |
    1019.119     1207    1012.2       47    SwPowerCap   |====================            |
    1070.110     1207    1012.2       47    SwPowerCap   |====================            |
    1120.899     1170    1001.7       48    SwPowerCap   |===================             |
    1171.804     1170    1001.7       48    SwPowerCap   |===================             |
    1222.470     1207     997.7       48    SwPowerCap   |====================            |
    1273.488     1207     997.7       48    SwPowerCap   |====================            |
    1324.193     1170     994.8       48    SwPowerCap   |===================             |
    1375.183     1170     994.8       48    SwPowerCap   |===================             |
    1425.962     1192     990.8       48    SwPowerCap   |===================             |
    1477.009     1192     990.8       48    SwPowerCap   |===================             |
    1527.745     1222     988.4       48    SwPowerCap   |====================            |
    1578.624     1222     988.4       48    SwPowerCap   |====================            |
    1629.368     1215     993.8       48    SwPowerCap   |====================            |
    1680.211     1215     993.8       48    SwPowerCap   |====================            |
    1730.962     1200     995.6       48    SwPowerCap   |====================            |
    1781.939     1200     995.6       48    SwPowerCap   |====================            |
    1832.700     1170     992.8       48    SwPowerCap   |===================             |
    1883.737     1170     992.8       48    SwPowerCap   |===================             |
    1934.496     1170     992.5       48    SwPowerCap   |===================             |
    1985.474     1170     992.5       48    SwPowerCap   |===================             |
    2036.359     1170     993.1       48    SwPowerCap   |===================             |
    2086.399     1170     993.1       48    SwPowerCap   |===================             |
    2137.153     1170     992.6       48    SwPowerCap   |===================             |
    2188.136     1170     992.6       48    SwPowerCap   |===================             |
    2238.863     1185     993.3       48    SwPowerCap   |===================             |
    2289.857     1185     993.3       48    SwPowerCap   |===================             |
    2340.608     1170     994.2       48    SwPowerCap   |===================             |
    2391.611     1170     994.2       48    SwPowerCap   |===================             |
    2442.294     1170     994.4       48    SwPowerCap   |===================             |
    2493.240     1170     994.4       48    SwPowerCap   |===================             |
    2544.004     1230     992.7       49    SwPowerCap   |====================            |
    2594.814     1230     992.7       49    SwPowerCap   |====================            |
    2645.527     1162     992.4       49    SwPowerCap   |===================             |
    2696.320     1162     992.4       49    SwPowerCap   |===================             |
    2747.002     1230     991.6       49    SwPowerCap   |====================            |
    2797.826     1230     991.6       49    SwPowerCap   |====================            |
    2848.472     1192     990.1       48    SwPowerCap   |===================             |
    2899.414     1192     990.1       48    SwPowerCap   |===================             |
    2950.098     1185     990.4       49    SwPowerCap   |===================             |
    3001.033     1185     990.4       49    SwPowerCap   |===================             |
    3051.823     1170     990.2       49    SwPowerCap   |===================             |
    3104.854     1170     990.2       49    SwPowerCap   |===================             |
    3155.617     1185     988.8       48    SwPowerCap   |===================             |
    3207.602     1162     988.8       48    SwPowerCap   |===================             |
    3258.366     1162     989.1       49    SwPowerCap   |===================             |
    3309.321     1230     988.7       49    SwPowerCap   |====================            |
    3359.972     1230     988.7       49    SwPowerCap   |====================            |
    3410.914     1177     988.3       49    SwPowerCap   |===================             |
    3461.586     1177     988.3       49    SwPowerCap   |===================             |
    3512.545     1200     988.9       49    SwPowerCap   |====================            |
    3563.317     1200     988.9       49    SwPowerCap   |====================            |
    3614.127     1215     987.3       49    SwPowerCap   |====================            |
    3664.868     1215     987.3       49    SwPowerCap   |====================            |
    3715.680     1207     986.7       49    SwPowerCap   |====================            |
    3766.456     1207     986.7       49    SwPowerCap   |====================            |
    3817.339     1162     987.4       49    SwPowerCap   |===================             |
    3868.077     1162     987.4       49    SwPowerCap   |===================             |
    3919.012     1230     987.7       49    SwPowerCap   |====================            |
    3969.749     1230     987.7       49    SwPowerCap   |====================            |
    4020.718     1222     988.4       49    SwPowerCap   |====================            |
    4071.573     1222     988.4       49    SwPowerCap   |====================            |
Average Runtime: 49793.4 us
Average Throughput: 1413.21 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 74 / 74, task rows: 32 / 32
Allocated device memory
Initialized device memory
cuBLASLt M 16384 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 16384 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4195.504 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4085 J (avg 973.9 W over window)
SM Clock: avg 1293.5 MHz sd 136.9 MHz min 1177 MHz max 1965 MHz
Power: avg 893.8 W min 258.434 W max 1015.81 W
Temp: avg 53.2 C min 39 C max 56 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.356     1965     258.4       39          none   |================================|
      52.035     1965     297.9       39          none   |================================|
     102.275     1965     297.9       39          none   |================================|
     152.816     1327     373.3       48    SwPowerCap   |======================          |
     203.092     1327     373.3       48    SwPowerCap   |======================          |
     253.612     1305     455.6       49    SwPowerCap   |=====================           |
     303.850     1305     455.6       49    SwPowerCap   |=====================           |
     354.967     1350     536.8       51    SwPowerCap   |======================          |
     405.712     1350     536.8       51    SwPowerCap   |======================          |
     456.184     1275     616.7       51    SwPowerCap   |=====================           |
     506.298     1275     616.7       51    SwPowerCap   |=====================           |
     556.904     1185     687.3       52    SwPowerCap   |===================             |
     607.149     1185     687.3       52    SwPowerCap   |===================             |
     657.506     1320     761.2       52    SwPowerCap   |=====================           |
     707.852     1320     761.2       52    SwPowerCap   |=====================           |
     758.177     1305     836.2       52    SwPowerCap   |=====================           |
     808.460     1305     836.2       52    SwPowerCap   |=====================           |
     858.885     1185     907.5       53    SwPowerCap   |===================             |
     909.942     1185     907.5       53    SwPowerCap   |===================             |
     960.238     1290     975.0       52    SwPowerCap   |=====================           |
    1010.369     1290     975.0       52    SwPowerCap   |=====================           |
    1060.827     1267    1015.8       54    SwPowerCap   |=====================           |
    1111.058     1267    1015.8       54    SwPowerCap   |=====================           |
    1161.556     1237     998.8       53    SwPowerCap   |====================            |
    1211.878     1237     998.8       53    SwPowerCap   |====================            |
    1262.513     1275    1001.8       54    SwPowerCap   |=====================           |
    1312.843     1275    1001.8       54    SwPowerCap   |=====================           |
    1363.326     1230     990.2       53    SwPowerCap   |====================            |
    1413.504     1230     990.2       53    SwPowerCap   |====================            |
    1463.948     1237     988.1       54    SwPowerCap   |====================            |
    1514.175     1237     988.1       54    SwPowerCap   |====================            |
    1564.565     1305     984.4       53    SwPowerCap   |=====================           |
    1614.724     1305     984.4       53    SwPowerCap   |=====================           |
    1665.251     1282     986.2       53    SwPowerCap   |=====================           |
    1715.860     1282     986.2       53    SwPowerCap   |=====================           |
    1766.871     1237     979.9       54    SwPowerCap   |====================            |
    1817.254     1237     979.9       54    SwPowerCap   |====================            |
    1867.880     1177     974.3       54    SwPowerCap   |===================             |
    1918.084     1177     974.3       54    SwPowerCap   |===================             |
    1969.217     1237     976.2       54    SwPowerCap   |====================            |
    2020.092     1237     976.2       54    SwPowerCap   |====================            |
    2070.554     1320     973.4       54    SwPowerCap   |=====================           |
    2120.830     1320     973.4       54    SwPowerCap   |=====================           |
    2171.518     1237     976.0       54    SwPowerCap   |====================            |
    2221.893     1237     976.0       54    SwPowerCap   |====================            |
    2272.433     1275     972.3       54    SwPowerCap   |=====================           |
    2322.880     1275     972.3       54    SwPowerCap   |=====================           |
    2373.434     1327     974.8       54    SwPowerCap   |======================          |
    2423.793     1327     974.8       54    SwPowerCap   |======================          |
    2474.333     1237     973.4       55    SwPowerCap   |====================            |
    2524.616     1237     973.4       55    SwPowerCap   |====================            |
    2575.140     1237     980.5       55    SwPowerCap   |====================            |
    2625.336     1237     980.5       55    SwPowerCap   |====================            |
    2676.208     1222     976.6       55    SwPowerCap   |====================            |
    2726.904     1222     976.6       55    SwPowerCap   |====================            |
    2777.744     1327     982.6       55    SwPowerCap   |======================          |
    2828.336     1327     982.6       55    SwPowerCap   |======================          |
    2879.220     1327     987.7       55    SwPowerCap   |======================          |
    2929.889     1327     987.7       55    SwPowerCap   |======================          |
    2980.499     1237     986.3       55    SwPowerCap   |====================            |
    3030.822     1237     986.3       55    SwPowerCap   |====================            |
    3081.515     1237     988.8       55    SwPowerCap   |====================            |
    3131.964     1237     988.8       55    SwPowerCap   |====================            |
    3182.518     1237     986.6       55    SwPowerCap   |====================            |
    3232.815     1237     986.6       55    SwPowerCap   |====================            |
    3283.821     1260     985.0       55    SwPowerCap   |=====================           |
    3334.365     1260     985.0       55    SwPowerCap   |=====================           |
    3385.347     1237     984.8       55    SwPowerCap   |====================            |
    3436.142     1237     984.8       55    SwPowerCap   |====================            |
    3486.880     1327     989.7       56    SwPowerCap   |======================          |
    3537.214     1327     989.7       56    SwPowerCap   |======================          |
    3588.143     1290     985.4       55    SwPowerCap   |=====================           |
    3639.148     1290     985.4       55    SwPowerCap   |=====================           |
    3689.502     1290     988.2       55    SwPowerCap   |=====================           |
    3740.602     1290     988.2       55    SwPowerCap   |=====================           |
    3791.140     1237     982.6       55    SwPowerCap   |====================            |
    3841.842     1237     982.6       55    SwPowerCap   |====================            |
    3892.522     1327     980.7       55    SwPowerCap   |======================          |
    3942.878     1327     980.7       55    SwPowerCap   |======================          |
    3993.907     1260     983.0       55    SwPowerCap   |=====================           |
    4044.207     1260     983.0       55    SwPowerCap   |=====================           |
    4094.822     1260     983.7       55    SwPowerCap   |=====================           |
    4144.906     1260     983.7       55    SwPowerCap   |=====================           |
Average Runtime: 50789.7 us
Average Throughput: 1385.49 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Die SMs: 70 / 78, task rows: 30 / 34
Allocated device memory
Initialized device memory
cuBLASLt M 15360 SMs 70: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 17408 SMs 78: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 4097.052 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4032 J (avg 984.3 W over window)
SM Clock: avg 1339.3 MHz sd 105.9 MHz min 1260 MHz max 1965 MHz
Power: avg 893.8 W min 253.93 W max 1024.51 W
Temp: avg 48.9 C min 35 C max 50 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.111     1965     253.9       35          none   |================================|
      53.294     1965     253.9       35          none   |================================|
     104.159     1492     334.2       45          none   |========================        |
     155.016     1492     334.2       45          none   |========================        |
     205.854     1305     413.8       45    SwPowerCap   |=====================           |
     256.679     1305     413.8       45    SwPowerCap   |=====================           |
     314.588     1372     492.8       47    SwPowerCap   |======================          |
     365.509     1372     492.8       47    SwPowerCap   |======================          |
     416.562     1335     569.0       48    SwPowerCap   |======================          |
     467.556     1335     569.0       48    SwPowerCap   |======================          |
     518.610     1357     649.5       48    SwPowerCap   |======================          |
     569.486     1357     649.5       48    SwPowerCap   |======================          |
     620.362     1260     719.1       48    SwPowerCap   |=====================           |
     672.322     1260     719.1       48    SwPowerCap   |=====================           |
     723.078     1305     795.2       48    SwPowerCap   |=====================           |
     773.954     1305     795.2       48    SwPowerCap   |=====================           |
     824.792     1335     864.4       49    SwPowerCap   |======================          |
     875.630     1335     864.4       49    SwPowerCap   |======================          |
     926.472     1365     939.4       48    SwPowerCap   |======================          |
     977.220     1365     939.4       48    SwPowerCap   |======================          |
    1028.084     1327    1024.5       49    SwPowerCap   |======================          |
    1078.944     1327    1024.5       49    SwPowerCap   |======================          |
    1129.839     1320    1004.6       49    SwPowerCap   |=====================           |
    1180.770     1320    1004.6       49    SwPowerCap   |=====================           |
    1231.606     1342     997.4       49    SwPowerCap   |======================          |
    1282.502     1342     997.4       49    SwPowerCap   |======================          |
    1333.345     1327     993.9       49    SwPowerCap   |======================          |
    1384.331     1327     993.9       49    SwPowerCap   |======================          |
    1435.217     1297     991.7       49    SwPowerCap   |=====================           |
    1486.141     1297     991.7       49    SwPowerCap   |=====================           |
    1537.001     1342     987.7       49    SwPowerCap   |======================          |
    1587.851     1342     987.7       49    SwPowerCap   |======================          |
    1638.674     1320     990.3       50    SwPowerCap   |=====================           |
    1689.547     1320     990.3       50    SwPowerCap   |=====================           |
    1740.293     1335     991.8       50    SwPowerCap   |======================          |
    1791.193     1335     991.8       50    SwPowerCap   |======================          |
    1841.868     1335     992.6       50    SwPowerCap   |======================          |
    1892.790     1335     992.6       50    SwPowerCap   |======================          |
    1943.470     1320     992.1       50    SwPowerCap   |=====================           |
    1994.348     1320     992.1       50    SwPowerCap   |=====================           |
    2045.105     1305     990.7       50    SwPowerCap   |=====================           |
    2096.110     1305     990.7       50    SwPowerCap   |=====================           |
    2146.830     1305     990.3       50    SwPowerCap   |=====================           |
    2201.006     1305     990.3       50    SwPowerCap   |=====================           |
    2252.791     1305     990.7       50    SwPowerCap   |=====================           |
    2309.857     1305     991.1       50    SwPowerCap   |=====================           |
    2364.832     1305     991.1       50    SwPowerCap   |=====================           |
    2415.933     1305     989.1       50    SwPowerCap   |=====================           |
    2466.846     1305     989.1       50    SwPowerCap   |=====================           |
    2517.721     1305     989.6       50    SwPowerCap   |=====================           |
    2568.619     1305     989.6       50    SwPowerCap   |=====================           |
    2619.467     1305     989.4       50    SwPowerCap   |=====================           |
    2670.355     1305     989.4       50    SwPowerCap   |=====================           |
    2721.152     1305     987.5       50    SwPowerCap   |=====================           |
    2772.080     1305     987.5       50    SwPowerCap   |=====================           |
    2822.964     1305     987.4       50    SwPowerCap   |=====================           |
    2873.875     1305     987.4       50    SwPowerCap   |=====================           |
    2924.800     1305     986.6       50    SwPowerCap   |=====================           |
    2975.623     1305     986.6       50    SwPowerCap   |=====================           |
    3027.552     1312     985.8       50    SwPowerCap   |=====================           |
    3078.510     1312     985.8       50    SwPowerCap   |=====================           |
    3129.452     1320     985.6       50    SwPowerCap   |=====================           |
    3180.431     1320     985.6       50    SwPowerCap   |=====================           |
    3231.442     1305     986.9       50    SwPowerCap   |=====================           |
    3282.406     1305     986.9       50    SwPowerCap   |=====================           |
    3333.360     1290     986.6       50    SwPowerCap   |=====================           |
    3384.400     1290     986.6       50    SwPowerCap   |=====================           |
    3435.351     1305     986.2       50    SwPowerCap   |=====================           |
    3486.355     1305     986.2       50    SwPowerCap   |=====================           |
    3537.284     1320     986.0       50    SwPowerCap   |=====================           |
    3588.226     1320     986.0       50    SwPowerCap   |=====================           |
    3639.123     1290     985.7       50    SwPowerCap   |=====================           |
    3690.069     1290     985.7       50    SwPowerCap   |=====================           |
    3740.921     1335     986.6       50    SwPowerCap   |======================          |
    3791.874     1335     986.6       50    SwPowerCap   |======================          |
    3842.733     1335     986.4       50    SwPowerCap   |======================          |
    3893.650     1335     986.4       50    SwPowerCap   |======================          |
    3944.565     1335     987.7       50    SwPowerCap   |======================          |
    3995.440     1335     987.7       50    SwPowerCap   |======================          |
    4046.362     1342     986.4       50    SwPowerCap   |======================          |
Average Runtime: 49319.7 us
Average Throughput: 1426.79 TFLOP/s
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
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 4069.372 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4034 J (avg 991.3 W over window)
SM Clock: avg 1301.6 MHz sd 107.8 MHz min 1245 MHz max 1965 MHz
Power: avg 891.2 W min 226.93 W max 1010.06 W
Temp: avg 47.5 C min 32 C max 50 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.306     1965     226.9       32          none   |================================|
      52.466     1965     232.1       32          none   |================================|
     103.356     1260     232.1       32          none   |=====================           |
     154.262     1260     320.4       40          none   |=====================           |
     205.200     1327     409.6       42          none   |======================          |
     256.022     1327     409.6       42    SwPowerCap   |======================          |
     306.935     1357     485.2       44    SwPowerCap   |======================          |
     357.769     1357     485.2       44    SwPowerCap   |======================          |
     408.623     1305     563.2       45    SwPowerCap   |=====================           |
     459.544     1305     563.2       45    SwPowerCap   |=====================           |
     510.373     1305     639.5       46    SwPowerCap   |=====================           |
     561.213     1305     639.5       46    SwPowerCap   |=====================           |
     612.021     1282     710.4       46    SwPowerCap   |=====================           |
     662.786     1282     710.4       46    SwPowerCap   |=====================           |
     713.543     1282     784.2       46    SwPowerCap   |=====================           |
     764.483     1282     784.2       46    SwPowerCap   |=====================           |
     815.297     1282     859.5       47    SwPowerCap   |=====================           |
     866.171     1282     859.5       47    SwPowerCap   |=====================           |
     917.014     1267     934.9       47    SwPowerCap   |=====================           |
     967.871     1267     934.9       47    SwPowerCap   |=====================           |
    1018.744     1275    1010.1       47    SwPowerCap   |=====================           |
    1069.622     1275    1010.1       47    SwPowerCap   |=====================           |
    1120.495     1282    1000.4       48    SwPowerCap   |=====================           |
    1171.369     1282    1000.4       48    SwPowerCap   |=====================           |
    1222.249     1290     998.3       48    SwPowerCap   |=====================           |
    1273.143     1290     998.3       48    SwPowerCap   |=====================           |
    1324.018     1282     992.8       48    SwPowerCap   |=====================           |
    1374.892     1282     992.8       48    SwPowerCap   |=====================           |
    1425.798     1282     988.9       48    SwPowerCap   |=====================           |
    1476.705     1282     988.9       48    SwPowerCap   |=====================           |
    1527.533     1282     987.6       48    SwPowerCap   |=====================           |
    1578.337     1282     987.6       48    SwPowerCap   |=====================           |
    1629.154     1275     991.0       48    SwPowerCap   |=====================           |
    1679.910     1275     991.0       48    SwPowerCap   |=====================           |
    1730.651     1282     991.8       48    SwPowerCap   |=====================           |
    1781.591     1282     991.8       48    SwPowerCap   |=====================           |
    1832.385     1282     991.7       49    SwPowerCap   |=====================           |
    1883.204     1282     991.7       49    SwPowerCap   |=====================           |
    1934.071     1282     991.3       49    SwPowerCap   |=====================           |
    1984.895     1282     991.3       49    SwPowerCap   |=====================           |
    2035.770     1282     990.7       49    SwPowerCap   |=====================           |
    2086.528     1282     990.7       49    SwPowerCap   |=====================           |
    2137.358     1282     990.8       49    SwPowerCap   |=====================           |
    2188.130     1282     990.8       49    SwPowerCap   |=====================           |
    2238.955     1290     990.5       49    SwPowerCap   |=====================           |
    2289.733     1290     990.5       49    SwPowerCap   |=====================           |
    2340.600     1290     989.2       49    SwPowerCap   |=====================           |
    2391.466     1290     989.2       49    SwPowerCap   |=====================           |
    2442.346     1245     989.8       49    SwPowerCap   |====================            |
    2493.196     1245     989.8       49    SwPowerCap   |====================            |
    2543.952     1282     989.4       49    SwPowerCap   |=====================           |
    2594.735     1282     989.4       49    SwPowerCap   |=====================           |
    2645.469     1290     989.4       49    SwPowerCap   |=====================           |
    2696.239     1290     989.4       49    SwPowerCap   |=====================           |
    2747.054     1282     989.4       49    SwPowerCap   |=====================           |
    2797.922     1282     989.4       49    SwPowerCap   |=====================           |
    2848.793     1267     989.9       49    SwPowerCap   |=====================           |
    2899.659     1267     989.9       49    SwPowerCap   |=====================           |
    2950.529     1290     989.0       49    SwPowerCap   |=====================           |
    3001.408     1290     989.0       49    SwPowerCap   |=====================           |
    3052.279     1267     989.7       50    SwPowerCap   |=====================           |
    3103.185     1267     989.7       50    SwPowerCap   |=====================           |
    3154.027     1290     989.6       50    SwPowerCap   |=====================           |
    3204.901     1275     989.6       50    SwPowerCap   |=====================           |
    3255.772     1275     990.1       50    SwPowerCap   |=====================           |
    3306.655     1297     991.5       50    SwPowerCap   |=====================           |
    3357.528     1297     991.5       50    SwPowerCap   |=====================           |
    3408.388     1297     990.9       50    SwPowerCap   |=====================           |
    3459.290     1297     990.9       50    SwPowerCap   |=====================           |
    3510.132     1290     991.9       50    SwPowerCap   |=====================           |
    3560.926     1290     991.9       50    SwPowerCap   |=====================           |
    3611.740     1245     991.8       50    SwPowerCap   |====================            |
    3662.500     1245     991.8       50    SwPowerCap   |====================            |
    3713.261     1290     992.3       50    SwPowerCap   |=====================           |
    3764.081     1290     992.3       50    SwPowerCap   |=====================           |
    3814.838     1290     992.5       50    SwPowerCap   |=====================           |
    3865.708     1290     992.5       50    SwPowerCap   |=====================           |
    3916.530     1275     992.6       50    SwPowerCap   |=====================           |
    3967.406     1275     992.6       50    SwPowerCap   |=====================           |
    4018.278     1297     992.6       50    SwPowerCap   |=====================           |
Average Runtime: 203.249 us
Average Throughput: 1352.42 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 4007.223 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3979 J (avg 993.2 W over window)
SM Clock: avg 1330.7 MHz sd 127.2 MHz min 1282 MHz max 1965 MHz
Power: avg 886.3 W min 207.587 W max 1017.96 W
Temp: avg 47.8 C min 33 C max 50 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.195     1965     207.6       33          none   |================================|
      51.758     1965     231.7       39          none   |================================|
     102.338     1965     231.7       39          none   |================================|
     153.015     1342     320.8       42    SwPowerCap   |======================          |
     203.589     1342     320.8       42    SwPowerCap   |======================          |
     254.379     1357     410.3       44    SwPowerCap   |======================          |
     305.010     1357     410.3       44    SwPowerCap   |======================          |
     355.696     1350     497.7       46    SwPowerCap   |======================          |
     406.396     1350     497.7       46    SwPowerCap   |======================          |
     457.127     1342     578.2       46    SwPowerCap   |======================          |
     507.849     1342     578.2       46    SwPowerCap   |======================          |
     558.557     1282     647.3       46    SwPowerCap   |=====================           |
     609.286     1282     647.3       46    SwPowerCap   |=====================           |
     660.015     1290     731.3       47    SwPowerCap   |=====================           |
     710.739     1290     731.3       47    SwPowerCap   |=====================           |
     761.446     1290     806.8       47    SwPowerCap   |=====================           |
     812.148     1290     806.8       47    SwPowerCap   |=====================           |
     862.890     1320     868.3       48    SwPowerCap   |=====================           |
     913.602     1320     868.3       48    SwPowerCap   |=====================           |
     964.338     1320     957.5       48    SwPowerCap   |=====================           |
    1015.062     1320     957.5       48    SwPowerCap   |=====================           |
    1065.739     1305    1018.0       48    SwPowerCap   |=====================           |
    1116.417     1305    1018.0       48    SwPowerCap   |=====================           |
    1167.015     1305    1003.4       48    SwPowerCap   |=====================           |
    1217.716     1305    1003.4       48    SwPowerCap   |=====================           |
    1268.385     1305     999.0       48    SwPowerCap   |=====================           |
    1319.070     1305     999.0       48    SwPowerCap   |=====================           |
    1369.806     1312     994.6       48    SwPowerCap   |=====================           |
    1420.531     1312     994.6       48    SwPowerCap   |=====================           |
    1471.248     1312     991.8       48    SwPowerCap   |=====================           |
    1521.976     1312     991.8       48    SwPowerCap   |=====================           |
    1572.710     1290     992.9       48    SwPowerCap   |=====================           |
    1623.443     1290     992.9       48    SwPowerCap   |=====================           |
    1674.170     1297     995.3       48    SwPowerCap   |=====================           |
    1724.942     1297     995.3       48    SwPowerCap   |=====================           |
    1775.683     1305     995.3       49    SwPowerCap   |=====================           |
    1826.386     1305     995.3       49    SwPowerCap   |=====================           |
    1877.145     1290     995.6       49    SwPowerCap   |=====================           |
    1927.888     1290     995.6       49    SwPowerCap   |=====================           |
    1978.615     1305     993.8       49    SwPowerCap   |=====================           |
    2029.339     1305     993.8       49    SwPowerCap   |=====================           |
    2080.007     1305     993.2       49    SwPowerCap   |=====================           |
    2130.688     1305     993.2       49    SwPowerCap   |=====================           |
    2181.242     1312     994.4       49    SwPowerCap   |=====================           |
    2231.941     1312     994.4       49    SwPowerCap   |=====================           |
    2282.618     1290     995.6       49    SwPowerCap   |=====================           |
    2333.292     1312     995.6       49    SwPowerCap   |=====================           |
    2384.034     1312     993.6       49    SwPowerCap   |=====================           |
    2434.773     1290     993.6       49    SwPowerCap   |=====================           |
    2485.508     1290     993.0       49    SwPowerCap   |=====================           |
    2536.255     1305     992.0       49    SwPowerCap   |=====================           |
    2587.000     1305     992.0       49    SwPowerCap   |=====================           |
    2637.739     1290     992.7       49    SwPowerCap   |=====================           |
    2688.468     1290     992.7       49    SwPowerCap   |=====================           |
    2739.199     1312     994.0       49    SwPowerCap   |=====================           |
    2789.941     1312     994.0       49    SwPowerCap   |=====================           |
    2840.688     1297     993.3       49    SwPowerCap   |=====================           |
    2891.433     1297     993.3       49    SwPowerCap   |=====================           |
    2942.176     1282     994.8       49    SwPowerCap   |=====================           |
    2992.920     1282     994.8       49    SwPowerCap   |=====================           |
    3043.668     1297     994.4       49    SwPowerCap   |=====================           |
    3094.352     1297     994.4       49    SwPowerCap   |=====================           |
    3145.036     1297     993.9       49    SwPowerCap   |=====================           |
    3195.650     1297     993.9       49    SwPowerCap   |=====================           |
    3246.325     1297     991.6       49    SwPowerCap   |=====================           |
    3296.942     1297     991.6       49    SwPowerCap   |=====================           |
    3347.626     1297     992.9       49    SwPowerCap   |=====================           |
    3398.374     1297     992.9       49    SwPowerCap   |=====================           |
    3449.111     1290     993.7       50    SwPowerCap   |=====================           |
    3499.845     1290     993.7       50    SwPowerCap   |=====================           |
    3550.590     1305     994.0       50    SwPowerCap   |=====================           |
    3601.313     1305     994.0       50    SwPowerCap   |=====================           |
    3652.052     1305     993.4       50    SwPowerCap   |=====================           |
    3702.785     1305     993.4       50    SwPowerCap   |=====================           |
    3753.530     1305     993.5       50    SwPowerCap   |=====================           |
    3804.245     1305     993.5       50    SwPowerCap   |=====================           |
    3854.985     1297     992.8       50    SwPowerCap   |=====================           |
    3905.712     1297     992.8       50    SwPowerCap   |=====================           |
    3956.456     1312     993.1       50    SwPowerCap   |=====================           |
Average Runtime: 200.391 us
Average Throughput: 1371.71 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 4020.205 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4013 J (avg 998.3 W over window)
SM Clock: avg 1324.4 MHz sd 130.0 MHz min 1222 MHz max 1965 MHz
Power: avg 893.9 W min 235.273 W max 1014.39 W
Temp: avg 55.6 C min 40 C max 58 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.290     1965     235.3       40          none   |================================|
      52.002     1965     272.5       40          none   |================================|
     102.929     1965     272.5       40          none   |================================|
     153.884     1410     370.2       50    SwPowerCap   |=======================         |
     204.795     1410     370.2       50    SwPowerCap   |=======================         |
     255.715     1267     448.4       51    SwPowerCap   |=====================           |
     306.645     1267     448.4       51    SwPowerCap   |=====================           |
     357.644     1357     524.3       53    SwPowerCap   |======================          |
     408.564     1357     524.3       53    SwPowerCap   |======================          |
     459.456     1350     608.3       54    SwPowerCap   |======================          |
     510.315     1350     608.3       54    SwPowerCap   |======================          |
     561.145     1222     674.6       54    SwPowerCap   |====================            |
     611.981     1222     674.6       54    SwPowerCap   |====================            |
     662.844     1282     741.4       53    SwPowerCap   |=====================           |
     713.646     1282     741.4       53    SwPowerCap   |=====================           |
     764.617     1305     820.3       55    SwPowerCap   |=====================           |
     815.505     1305     820.3       55    SwPowerCap   |=====================           |
     866.478     1267     890.7       55    SwPowerCap   |=====================           |
     917.320     1267     890.7       55    SwPowerCap   |=====================           |
     968.227     1312     966.1       55    SwPowerCap   |=====================           |
    1019.107     1312     966.1       55    SwPowerCap   |=====================           |
    1070.068     1305    1014.4       56    SwPowerCap   |=====================           |
    1120.958     1305    1014.4       56    SwPowerCap   |=====================           |
    1171.838     1297     997.1       56    SwPowerCap   |=====================           |
    1222.758     1297     997.1       56    SwPowerCap   |=====================           |
    1273.722     1297     995.9       56    SwPowerCap   |=====================           |
    1324.660     1297     995.9       56    SwPowerCap   |=====================           |
    1375.718     1290     991.8       56    SwPowerCap   |=====================           |
    1426.628     1290     991.8       56    SwPowerCap   |=====================           |
    1477.468     1297     986.9       56    SwPowerCap   |=====================           |
    1528.318     1297     986.9       56    SwPowerCap   |=====================           |
    1579.147     1297     990.8       56    SwPowerCap   |=====================           |
    1629.956     1297     990.8       56    SwPowerCap   |=====================           |
    1680.838     1297     996.3       57    SwPowerCap   |=====================           |
    1731.685     1297     996.3       57    SwPowerCap   |=====================           |
    1782.594     1297     994.1       57    SwPowerCap   |=====================           |
    1833.502     1297     994.1       57    SwPowerCap   |=====================           |
    1884.439     1297     996.4       57    SwPowerCap   |=====================           |
    1935.319     1297     996.4       57    SwPowerCap   |=====================           |
    1986.214     1297     995.8       57    SwPowerCap   |=====================           |
    2037.087     1297     995.8       57    SwPowerCap   |=====================           |
    2088.030     1297     994.9       57    SwPowerCap   |=====================           |
    2138.946     1297     994.9       57    SwPowerCap   |=====================           |
    2189.846     1297     995.2       57    SwPowerCap   |=====================           |
    2240.745     1297     995.2       57    SwPowerCap   |=====================           |
    2291.668     1297     995.3       57    SwPowerCap   |=====================           |
    2342.597     1297     995.3       57    SwPowerCap   |=====================           |
    2393.663     1297     995.4       57    SwPowerCap   |=====================           |
    2444.584     1297     995.4       57    SwPowerCap   |=====================           |
    2495.454     1297     995.7       57    SwPowerCap   |=====================           |
    2546.277     1297     995.7       57    SwPowerCap   |=====================           |
    2597.062     1305     995.3       57    SwPowerCap   |=====================           |
    2647.844     1297     995.3       57    SwPowerCap   |=====================           |
    2698.713     1297     995.6       57    SwPowerCap   |=====================           |
    2749.568     1297     995.6       57    SwPowerCap   |=====================           |
    2800.398     1297     995.7       57    SwPowerCap   |=====================           |
    2851.329     1297     995.9       57    SwPowerCap   |=====================           |
    2902.106     1297     995.9       57    SwPowerCap   |=====================           |
    2953.098     1297     996.1       58    SwPowerCap   |=====================           |
    3003.820     1297     996.1       58    SwPowerCap   |=====================           |
    3054.821     1297     995.5       58    SwPowerCap   |=====================           |
    3105.572     1297     995.5       58    SwPowerCap   |=====================           |
    3156.612     1282     995.6       58    SwPowerCap   |=====================           |
    3207.379     1282     995.6       58    SwPowerCap   |=====================           |
    3258.403     1297     995.5       58    SwPowerCap   |=====================           |
    3309.161     1297     995.5       58    SwPowerCap   |=====================           |
    3359.376     1282     995.6       58    SwPowerCap   |=====================           |
    3410.145     1282     995.6       58    SwPowerCap   |=====================           |
    3461.153     1297     995.4       58    SwPowerCap   |=====================           |
    3511.913     1297     995.4       58    SwPowerCap   |=====================           |
    3562.772     1305     995.6       58    SwPowerCap   |=====================           |
    3613.533     1305     995.6       58    SwPowerCap   |=====================           |
    3664.393     1297     995.5       58    SwPowerCap   |=====================           |
    3715.149     1297     995.5       58    SwPowerCap   |=====================           |
    3766.120     1297     995.3       58    SwPowerCap   |=====================           |
    3816.884     1297     995.3       58    SwPowerCap   |=====================           |
    3867.907     1297     995.0       58    SwPowerCap   |=====================           |
    3918.695     1297     995.0       58    SwPowerCap   |=====================           |
    3969.665     1297     994.8       58    SwPowerCap   |=====================           |
Average Runtime: 199.746 us
Average Throughput: 1376.14 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3969.957 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3868 J (avg 974.4 W over window)
SM Clock: avg 1336.5 MHz sd 109.6 MHz min 1267 MHz max 1965 MHz
Power: avg 882.3 W min 225.363 W max 1000.74 W
Temp: avg 41.4 C min 26 C max 44 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.309     1965     225.4       26          none   |================================|
      51.519     1965     225.4       26          none   |================================|
     102.385     1552     286.1       26          none   |=========================       |
     153.246     1552     286.1       26          none   |=========================       |
     204.192     1320     369.7       36    SwPowerCap   |=====================           |
     255.096     1320     369.7       36    SwPowerCap   |=====================           |
     306.076     1357     450.4       37    SwPowerCap   |======================          |
     357.079     1357     450.4       37    SwPowerCap   |======================          |
     408.045     1372     526.7       39    SwPowerCap   |======================          |
     459.011     1372     526.7       39    SwPowerCap   |======================          |
     509.999     1267     619.3       40    SwPowerCap   |=====================           |
     561.052     1267     619.3       40    SwPowerCap   |=====================           |
     612.040     1312     678.4       40    SwPowerCap   |=====================           |
     663.103     1312     678.4       40    SwPowerCap   |=====================           |
     714.101     1305     753.2       41    SwPowerCap   |=====================           |
     765.091     1305     753.2       41    SwPowerCap   |=====================           |
     815.990     1305     827.4       41    SwPowerCap   |=====================           |
     867.017     1305     827.4       41    SwPowerCap   |=====================           |
     917.824     1312     902.8       42    SwPowerCap   |=====================           |
     968.812     1312     902.8       42    SwPowerCap   |=====================           |
    1019.588     1320     979.1       42    SwPowerCap   |=====================           |
    1070.537     1320     979.1       42    SwPowerCap   |=====================           |
    1121.295     1312    1000.7       42    SwPowerCap   |=====================           |
    1172.237     1312    1000.7       42    SwPowerCap   |=====================           |
    1223.049     1312     997.1       42    SwPowerCap   |=====================           |
    1274.053     1312     997.1       42    SwPowerCap   |=====================           |
    1324.813     1312     994.7       42    SwPowerCap   |=====================           |
    1374.916     1312     994.7       42    SwPowerCap   |=====================           |
    1425.622     1312     991.3       42    SwPowerCap   |=====================           |
    1476.657     1312     991.3       42    SwPowerCap   |=====================           |
    1527.368     1312     988.7       43    SwPowerCap   |=====================           |
    1578.384     1312     988.7       43    SwPowerCap   |=====================           |
    1629.122     1312     990.7       43    SwPowerCap   |=====================           |
    1680.324     1312     990.7       43    SwPowerCap   |=====================           |
    1731.032     1312     992.2       43    SwPowerCap   |=====================           |
    1782.098     1312     993.2       43    SwPowerCap   |=====================           |
    1832.823     1312     993.2       43    SwPowerCap   |=====================           |
    1883.873     1312     993.1       43    SwPowerCap   |=====================           |
    1934.553     1312     993.1       43    SwPowerCap   |=====================           |
    1985.482     1312     992.6       43    SwPowerCap   |=====================           |
    2036.252     1312     992.6       43    SwPowerCap   |=====================           |
    2087.048     1312     992.3       43    SwPowerCap   |=====================           |
    2137.825     1312     992.3       43    SwPowerCap   |=====================           |
    2188.675     1312     992.3       43    SwPowerCap   |=====================           |
    2239.532     1312     992.3       43    SwPowerCap   |=====================           |
    2290.485     1312     992.5       43    SwPowerCap   |=====================           |
    2341.425     1312     992.5       43    SwPowerCap   |=====================           |
    2392.309     1312     992.7       43    SwPowerCap   |=====================           |
    2443.183     1312     992.7       43    SwPowerCap   |=====================           |
    2494.030     1312     992.6       43    SwPowerCap   |=====================           |
    2544.954     1312     992.6       43    SwPowerCap   |=====================           |
    2595.851     1312     992.4       43    SwPowerCap   |=====================           |
    2646.744     1312     992.4       43    SwPowerCap   |=====================           |
    2697.725     1312     992.2       43    SwPowerCap   |=====================           |
    2748.604     1312     992.2       43    SwPowerCap   |=====================           |
    2799.566     1312     992.0       43    SwPowerCap   |=====================           |
    2850.445     1312     992.0       43    SwPowerCap   |=====================           |
    2901.370     1312     992.0       43    SwPowerCap   |=====================           |
    2952.306     1312     992.0       43    SwPowerCap   |=====================           |
    3003.176     1312     992.0       43    SwPowerCap   |=====================           |
    3053.996     1312     992.0       43    SwPowerCap   |=====================           |
    3104.790     1312     991.9       43    SwPowerCap   |=====================           |
    3155.573     1312     991.9       43    SwPowerCap   |=====================           |
    3206.438     1312     991.7       43    SwPowerCap   |=====================           |
    3257.234     1312     991.7       43    SwPowerCap   |=====================           |
    3308.129     1312     991.7       43    SwPowerCap   |=====================           |
    3358.992     1312     991.7       43    SwPowerCap   |=====================           |
    3409.862     1312     991.4       43    SwPowerCap   |=====================           |
    3460.827     1312     991.4       43    SwPowerCap   |=====================           |
    3511.698     1312     991.4       43    SwPowerCap   |=====================           |
    3562.609     1312     991.4       43    SwPowerCap   |=====================           |
    3613.497     1312     991.5       44    SwPowerCap   |=====================           |
    3664.442     1312     991.5       44    SwPowerCap   |=====================           |
    3715.310     1312     991.6       44    SwPowerCap   |=====================           |
    3766.237     1312     991.6       44    SwPowerCap   |=====================           |
    3817.126     1312     991.8       44    SwPowerCap   |=====================           |
    3867.977     1312     991.8       44    SwPowerCap   |=====================           |
    3918.866     1312     991.9       44    SwPowerCap   |=====================           |
Average Runtime: 198.628 us
Average Throughput: 1383.88 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 4022.375 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3939 J (avg 979.5 W over window)
SM Clock: avg 1326.8 MHz sd 128.7 MHz min 1177 MHz max 1965 MHz
Power: avg 887.1 W min 233.4 W max 1015.1 W
Temp: avg 46.5 C min 31 C max 49 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.373     1965     233.4       31          none   |================================|
      51.802     1965     249.9       39          none   |================================|
     102.538     1965     249.9       39          none   |================================|
     153.533     1305     341.2       40          none   |=====================           |
     204.258     1305     341.2       40          none   |=====================           |
     255.143     1335     424.2       42    SwPowerCap   |======================          |
     305.855     1335     424.2       42    SwPowerCap   |======================          |
     356.789     1335     506.3       44    SwPowerCap   |======================          |
     407.117     1335     506.3       44    SwPowerCap   |======================          |
     458.192     1320     582.1       44    SwPowerCap   |=====================           |
     508.980     1320     582.1       44    SwPowerCap   |=====================           |
     559.689     1177     657.0       44    SwPowerCap   |===================             |
     610.477     1177     657.0       44    SwPowerCap   |===================             |
     661.511     1297     728.9       45    SwPowerCap   |=====================           |
     712.291     1297     728.9       45    SwPowerCap   |=====================           |
     763.241     1297     801.7       45    SwPowerCap   |=====================           |
     813.983     1297     801.7       45    SwPowerCap   |=====================           |
     864.889     1297     876.7       45    SwPowerCap   |=====================           |
     915.792     1297     876.7       45    SwPowerCap   |=====================           |
     966.810     1275     951.5       46    SwPowerCap   |=====================           |
    1017.534     1275     951.5       46    SwPowerCap   |=====================           |
    1068.541     1305    1015.1       46    SwPowerCap   |=====================           |
    1119.246     1305    1015.1       46    SwPowerCap   |=====================           |
    1170.281     1305    1000.1       46    SwPowerCap   |=====================           |
    1221.031     1305    1000.1       46    SwPowerCap   |=====================           |
    1272.023     1305     997.4       47    SwPowerCap   |=====================           |
    1322.783     1305     997.4       47    SwPowerCap   |=====================           |
    1373.718     1305     990.8       47    SwPowerCap   |=====================           |
    1424.541     1305     990.8       47    SwPowerCap   |=====================           |
    1475.508     1305     987.4       47    SwPowerCap   |=====================           |
    1526.257     1305     987.4       47    SwPowerCap   |=====================           |
    1577.681     1305     985.6       47    SwPowerCap   |=====================           |
    1628.686     1305     988.4       47    SwPowerCap   |=====================           |
    1679.599     1305     988.4       47    SwPowerCap   |=====================           |
    1730.383     1305     990.8       47    SwPowerCap   |=====================           |
    1781.383     1305     990.8       47    SwPowerCap   |=====================           |
    1832.188     1305     990.5       47    SwPowerCap   |=====================           |
    1882.986     1305     990.5       47    SwPowerCap   |=====================           |
    1933.987     1305     989.7       47    SwPowerCap   |=====================           |
    1984.717     1305     989.7       47    SwPowerCap   |=====================           |
    2035.663     1305     991.8       48    SwPowerCap   |=====================           |
    2086.448     1305     991.8       48    SwPowerCap   |=====================           |
    2137.368     1305     991.8       48    SwPowerCap   |=====================           |
    2188.151     1305     991.8       48    SwPowerCap   |=====================           |
    2239.108     1305     992.1       48    SwPowerCap   |=====================           |
    2289.862     1305     992.1       48    SwPowerCap   |=====================           |
    2340.823     1305     992.3       48    SwPowerCap   |=====================           |
    2391.534     1305     992.3       48    SwPowerCap   |=====================           |
    2442.542     1305     992.6       48    SwPowerCap   |=====================           |
    2493.282     1305     992.6       48    SwPowerCap   |=====================           |
    2544.281     1305     993.0       48    SwPowerCap   |=====================           |
    2595.014     1305     993.0       48    SwPowerCap   |=====================           |
    2645.910     1305     993.2       48    SwPowerCap   |=====================           |
    2696.980     1305     993.2       48    SwPowerCap   |=====================           |
    2747.873     1297     992.8       48    SwPowerCap   |=====================           |
    2798.606     1297     992.8       48    SwPowerCap   |=====================           |
    2849.532     1305     992.9       48    SwPowerCap   |=====================           |
    2900.335     1305     992.9       48    SwPowerCap   |=====================           |
    2951.334     1305     992.9       48    SwPowerCap   |=====================           |
    3002.076     1305     992.9       48    SwPowerCap   |=====================           |
    3057.123     1305     993.1       48    SwPowerCap   |=====================           |
    3107.861     1305     993.1       48    SwPowerCap   |=====================           |
    3158.872     1305     993.3       48    SwPowerCap   |=====================           |
    3209.601     1305     993.3       48    SwPowerCap   |=====================           |
    3260.493     1305     993.2       49    SwPowerCap   |=====================           |
    3311.195     1305     993.2       49    SwPowerCap   |=====================           |
    3362.093     1297     992.7       49    SwPowerCap   |=====================           |
    3412.832     1297     992.7       49    SwPowerCap   |=====================           |
    3463.848     1305     992.8       49    SwPowerCap   |=====================           |
    3514.599     1305     992.8       49    SwPowerCap   |=====================           |
    3565.593     1305     992.7       49    SwPowerCap   |=====================           |
    3616.320     1305     992.7       49    SwPowerCap   |=====================           |
    3667.202     1305     992.8       49    SwPowerCap   |=====================           |
    3717.919     1305     992.8       49    SwPowerCap   |=====================           |
    3768.800     1305     993.5       49    SwPowerCap   |=====================           |
    3819.498     1305     993.5       49    SwPowerCap   |=====================           |
    3870.454     1305     993.4       49    SwPowerCap   |=====================           |
    3921.344     1305     993.4       49    SwPowerCap   |=====================           |
    3971.676     1297     993.2       49    SwPowerCap   |=====================           |
Average Runtime: 200.041 us
Average Throughput: 1374.11 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3976.910 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3926 J (avg 987.4 W over window)
SM Clock: avg 1326.1 MHz sd 130.8 MHz min 1207 MHz max 1965 MHz
Power: avg 887.4 W min 217.693 W max 1017.51 W
Temp: avg 52.9 C min 38 C max 55 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.253     1965     217.7       38          none   |================================|
      51.578     1965     257.1       38          none   |================================|
     102.624     1965     257.1       38          none   |================================|
     153.397     1207     333.7       47    SwPowerCap   |====================            |
     204.433     1207     333.7       47    SwPowerCap   |====================            |
     255.207     1365     416.9       48    SwPowerCap   |======================          |
     306.267     1365     416.9       48    SwPowerCap   |======================          |
     357.078     1335     499.3       50    SwPowerCap   |======================          |
     407.132     1335     499.3       50    SwPowerCap   |======================          |
     458.045     1357     588.3       51    SwPowerCap   |======================          |
     509.080     1357     588.3       51    SwPowerCap   |======================          |
     559.819     1237     662.5       52    SwPowerCap   |====================            |
     610.797     1237     662.5       52    SwPowerCap   |====================            |
     661.563     1275     749.2       52    SwPowerCap   |=====================           |
     712.523     1275     749.2       52    SwPowerCap   |=====================           |
     763.258     1237     821.6       52    SwPowerCap   |====================            |
     814.230     1237     821.6       52    SwPowerCap   |====================            |
     864.966     1290     881.8       52    SwPowerCap   |=====================           |
     915.956     1290     881.8       52    SwPowerCap   |=====================           |
     966.699     1297     971.0       53    SwPowerCap   |=====================           |
    1018.786     1297     971.0       53    SwPowerCap   |=====================           |
    1069.614     1305    1017.5       53    SwPowerCap   |=====================           |
    1120.689     1305    1017.5       53    SwPowerCap   |=====================           |
    1171.479     1282    1001.6       53    SwPowerCap   |=====================           |
    1222.472     1282    1001.6       53    SwPowerCap   |=====================           |
    1273.208     1305    1000.0       53    SwPowerCap   |=====================           |
    1324.186     1305    1000.0       53    SwPowerCap   |=====================           |
    1374.985     1305     995.4       53    SwPowerCap   |=====================           |
    1425.183     1305     995.4       53    SwPowerCap   |=====================           |
    1475.940     1305     992.1       53    SwPowerCap   |=====================           |
    1526.957     1305     992.1       53    SwPowerCap   |=====================           |
    1577.709     1305     989.3       54    SwPowerCap   |=====================           |
    1628.727     1305     989.3       54    SwPowerCap   |=====================           |
    1679.438     1305     990.6       54    SwPowerCap   |=====================           |
    1730.336     1305     990.6       54    SwPowerCap   |=====================           |
    1781.027     1305     992.2       54    SwPowerCap   |=====================           |
    1833.057     1305     992.2       54    SwPowerCap   |=====================           |
    1886.988     1305     991.8       54    SwPowerCap   |=====================           |
    1937.914     1305     991.7       54    SwPowerCap   |=====================           |
    1988.819     1305     991.7       54    SwPowerCap   |=====================           |
    2039.763     1305     991.3       54    SwPowerCap   |=====================           |
    2090.682     1305     991.3       54    SwPowerCap   |=====================           |
    2141.648     1305     991.2       54    SwPowerCap   |=====================           |
    2192.467     1305     991.2       54    SwPowerCap   |=====================           |
    2243.404     1305     990.8       54    SwPowerCap   |=====================           |
    2294.309     1305     990.8       54    SwPowerCap   |=====================           |
    2345.210     1305     991.6       54    SwPowerCap   |=====================           |
    2396.170     1305     991.6       54    SwPowerCap   |=====================           |
    2447.205     1305     991.3       54    SwPowerCap   |=====================           |
    2498.197     1305     991.3       54    SwPowerCap   |=====================           |
    2549.132     1305     991.5       55    SwPowerCap   |=====================           |
    2600.100     1305     991.5       55    SwPowerCap   |=====================           |
    2650.957     1305     991.9       55    SwPowerCap   |=====================           |
    2701.928     1305     991.9       55    SwPowerCap   |=====================           |
    2752.781     1305     991.4       55    SwPowerCap   |=====================           |
    2803.775     1305     991.4       55    SwPowerCap   |=====================           |
    2854.641     1305     992.1       55    SwPowerCap   |=====================           |
    2905.594     1305     992.1       55    SwPowerCap   |=====================           |
    2956.541     1305     991.8       55    SwPowerCap   |=====================           |
    3007.490     1305     991.8       55    SwPowerCap   |=====================           |
    3058.417     1305     991.6       55    SwPowerCap   |=====================           |
    3109.354     1305     991.6       55    SwPowerCap   |=====================           |
    3162.262     1260     991.8       55    SwPowerCap   |=====================           |
    3213.200     1260     991.8       55    SwPowerCap   |=====================           |
    3263.945     1305     992.7       55    SwPowerCap   |=====================           |
    3314.980     1305     992.7       55    SwPowerCap   |=====================           |
    3365.803     1297     992.3       55    SwPowerCap   |=====================           |
    3416.843     1297     992.3       55    SwPowerCap   |=====================           |
    3467.707     1320     992.5       55    SwPowerCap   |=====================           |
    3518.763     1320     992.5       55    SwPowerCap   |=====================           |
    3569.565     1320     993.7       55    SwPowerCap   |=====================           |
    3620.572     1320     993.7       55    SwPowerCap   |=====================           |
    3671.372     1297     993.8       55    SwPowerCap   |=====================           |
    3722.389     1297     993.8       55    SwPowerCap   |=====================           |
    3773.202     1320     994.3       55    SwPowerCap   |=====================           |
    3824.295     1320     994.3       55    SwPowerCap   |=====================           |
    3875.096     1320     994.7       55    SwPowerCap   |=====================           |
    3926.199     1320     994.7       55    SwPowerCap   |=====================           |
Average Runtime: 197.923 us
Average Throughput: 1388.81 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3974.229 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3980 J (avg 1001.7 W over window)
SM Clock: avg 1330.9 MHz sd 132.1 MHz min 1185 MHz max 1965 MHz
Power: avg 890.5 W min 226.452 W max 1024.26 W
Temp: avg 45.8 C min 29 C max 49 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.240     1965     226.5       29          none   |================================|
      52.088     1965     256.3       29          none   |================================|
     103.121     1965     256.3       29          none   |================================|
     153.846     1470     363.6       39    SwPowerCap   |========================        |
     204.907     1470     363.6       39    SwPowerCap   |========================        |
     255.662     1185     442.9       42    SwPowerCap   |===================             |
     306.820     1185     442.9       42    SwPowerCap   |===================             |
     357.534     1372     509.3       42    SwPowerCap   |======================          |
     408.597     1372     509.3       42    SwPowerCap   |======================          |
     459.249     1252     601.5       43    SwPowerCap   |====================            |
     510.275     1252     601.5       43    SwPowerCap   |====================            |
     560.951     1252     671.7       43    SwPowerCap   |====================            |
     611.923     1252     671.7       43    SwPowerCap   |====================            |
     662.692     1320     744.3       44    SwPowerCap   |=====================           |
     713.568     1320     744.3       44    SwPowerCap   |=====================           |
     764.305     1320     820.1       45    SwPowerCap   |=====================           |
     815.291     1320     820.1       45    SwPowerCap   |=====================           |
     866.101     1297     895.4       45    SwPowerCap   |=====================           |
     917.031     1297     895.4       45    SwPowerCap   |=====================           |
     967.763     1335     972.4       46    SwPowerCap   |======================          |
    1018.765     1335     972.4       46    SwPowerCap   |======================          |
    1069.461     1290    1024.3       46    SwPowerCap   |=====================           |
    1120.549     1290    1024.3       46    SwPowerCap   |=====================           |
    1171.354     1305    1003.0       46    SwPowerCap   |=====================           |
    1222.340     1305    1003.0       46    SwPowerCap   |=====================           |
    1273.085     1305     993.9       46    SwPowerCap   |=====================           |
    1323.152     1305     993.9       46    SwPowerCap   |=====================           |
    1373.892     1305     991.6       46    SwPowerCap   |=====================           |
    1424.864     1305     991.6       46    SwPowerCap   |=====================           |
    1475.583     1305     986.3       47    SwPowerCap   |=====================           |
    1526.595     1305     986.3       47    SwPowerCap   |=====================           |
    1577.284     1305     991.1       47    SwPowerCap   |=====================           |
    1628.162     1305     991.1       47    SwPowerCap   |=====================           |
    1678.895     1305     994.5       47    SwPowerCap   |=====================           |
    1729.653     1305     994.5       47    SwPowerCap   |=====================           |
    1780.442     1305     993.9       47    SwPowerCap   |=====================           |
    1831.253     1305     993.9       47    SwPowerCap   |=====================           |
    1881.998     1305     993.7       47    SwPowerCap   |=====================           |
    1932.855     1305     993.7       47    SwPowerCap   |=====================           |
    1983.677     1305     992.7       47    SwPowerCap   |=====================           |
    2034.592     1305     992.7       47    SwPowerCap   |=====================           |
    2085.460     1305     992.7       47    SwPowerCap   |=====================           |
    2137.351     1305     992.6       47    SwPowerCap   |=====================           |
    2188.345     1305     992.6       47    SwPowerCap   |=====================           |
    2239.261     1305     992.2       47    SwPowerCap   |=====================           |
    2290.127     1305     992.2       47    SwPowerCap   |=====================           |
    2341.062     1305     992.5       47    SwPowerCap   |=====================           |
    2391.901     1305     992.5       47    SwPowerCap   |=====================           |
    2442.834     1305     992.2       47    SwPowerCap   |=====================           |
    2493.675     1305     992.2       47    SwPowerCap   |=====================           |
    2544.522     1297     992.3       48    SwPowerCap   |=====================           |
    2595.402     1297     992.3       48    SwPowerCap   |=====================           |
    2646.231     1305     992.6       48    SwPowerCap   |=====================           |
    2697.118     1305     992.6       48    SwPowerCap   |=====================           |
    2747.853     1305     992.8       48    SwPowerCap   |=====================           |
    2798.678     1305     992.8       48    SwPowerCap   |=====================           |
    2849.409     1305     993.2       48    SwPowerCap   |=====================           |
    2900.184     1305     993.2       48    SwPowerCap   |=====================           |
    2951.019     1305     993.3       48    SwPowerCap   |=====================           |
    3001.851     1305     993.3       48    SwPowerCap   |=====================           |
    3052.737     1305     993.4       48    SwPowerCap   |=====================           |
    3109.620     1305     993.4       48    SwPowerCap   |=====================           |
    3160.447     1305     993.6       48    SwPowerCap   |=====================           |
    3211.282     1305     993.6       48    SwPowerCap   |=====================           |
    3262.161     1305     994.0       48    SwPowerCap   |=====================           |
    3313.081     1305     994.0       48    SwPowerCap   |=====================           |
    3363.900     1305     993.7       48    SwPowerCap   |=====================           |
    3414.807     1305     993.7       48    SwPowerCap   |=====================           |
    3465.937     1297     993.8       48    SwPowerCap   |=====================           |
    3517.009     1297     993.8       48    SwPowerCap   |=====================           |
    3567.679     1305     993.8       48    SwPowerCap   |=====================           |
    3618.418     1305     993.8       48    SwPowerCap   |=====================           |
    3669.198     1305     993.5       49    SwPowerCap   |=====================           |
    3719.971     1305     993.5       49    SwPowerCap   |=====================           |
    3770.738     1297     993.4       49    SwPowerCap   |=====================           |
    3821.595     1297     993.4       49    SwPowerCap   |=====================           |
    3872.371     1305     993.5       49    SwPowerCap   |=====================           |
    3923.286     1305     993.5       49    SwPowerCap   |=====================           |
Average Runtime: 199.737 us
Average Throughput: 1376.2 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3978.124 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3887 J (avg 977.2 W over window)
SM Clock: avg 1324.1 MHz sd 110.9 MHz min 1267 MHz max 1965 MHz
Power: avg 884.6 W min 234.727 W max 1004.36 W
Temp: avg 49.9 C min 33 C max 53 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.429     1965     234.7       33          none   |================================|
      52.032     1965     234.7       33          none   |================================|
     103.033     1522     297.1       33          none   |=========================       |
     153.569     1522     297.1       33          none   |=========================       |
     203.969     1327     380.2       42    SwPowerCap   |======================          |
     254.831     1327     380.2       42    SwPowerCap   |======================          |
     305.539     1335     457.5       43    SwPowerCap   |======================          |
     356.322     1335     457.5       43    SwPowerCap   |======================          |
     408.128     1365     534.2       45    SwPowerCap   |======================          |
     458.786     1365     534.2       45    SwPowerCap   |======================          |
     509.317     1267     612.3       47    SwPowerCap   |=====================           |
     559.796     1267     612.3       47    SwPowerCap   |=====================           |
     610.571     1275     683.8       47    SwPowerCap   |=====================           |
     661.330     1275     683.8       47    SwPowerCap   |=====================           |
     711.918     1320     758.5       48    SwPowerCap   |=====================           |
     762.213     1320     758.5       48    SwPowerCap   |=====================           |
     812.970     1297     833.4       48    SwPowerCap   |=====================           |
     863.469     1297     833.4       48    SwPowerCap   |=====================           |
     914.248     1312     908.5       49    SwPowerCap   |=====================           |
     964.852     1312     908.5       49    SwPowerCap   |=====================           |
    1015.644     1297     983.2       50    SwPowerCap   |=====================           |
    1066.206     1297     983.2       50    SwPowerCap   |=====================           |
    1116.621     1297    1004.4       50    SwPowerCap   |=====================           |
    1167.088     1297    1004.4       50    SwPowerCap   |=====================           |
    1222.897     1290     998.7       51    SwPowerCap   |=====================           |
    1273.950     1297     994.7       51    SwPowerCap   |=====================           |
    1344.838     1297     994.7       51    SwPowerCap   |=====================           |
    1395.878     1297     992.4       51    SwPowerCap   |=====================           |
    1446.030     1297     992.4       51    SwPowerCap   |=====================           |
    1496.445     1290     989.3       51    SwPowerCap   |=====================           |
    1546.800     1290     989.3       51    SwPowerCap   |=====================           |
    1597.477     1290     992.4       51    SwPowerCap   |=====================           |
    1647.897     1290     992.4       51    SwPowerCap   |=====================           |
    1698.437     1297     992.1       52    SwPowerCap   |=====================           |
    1748.741     1297     992.1       52    SwPowerCap   |=====================           |
    1799.685     1320     992.3       52    SwPowerCap   |=====================           |
    1849.875     1320     992.3       52    SwPowerCap   |=====================           |
    1900.859     1312     990.9       52    SwPowerCap   |=====================           |
    1951.218     1312     990.9       52    SwPowerCap   |=====================           |
    2001.744     1297     990.9       52    SwPowerCap   |=====================           |
    2051.851     1297     990.9       52    SwPowerCap   |=====================           |
    2102.928     1290     992.9       52    SwPowerCap   |=====================           |
    2153.306     1290     992.9       52    SwPowerCap   |=====================           |
    2204.112     1290     992.2       52    SwPowerCap   |=====================           |
    2254.702     1290     992.2       52    SwPowerCap   |=====================           |
    2305.189     1312     992.2       52    SwPowerCap   |=====================           |
    2355.465     1312     992.2       52    SwPowerCap   |=====================           |
    2406.058     1297     992.9       52    SwPowerCap   |=====================           |
    2456.649     1297     992.9       52    SwPowerCap   |=====================           |
    2507.599     1312     992.2       52    SwPowerCap   |=====================           |
    2557.909     1312     992.2       52    SwPowerCap   |=====================           |
    2608.442     1290     993.5       52    SwPowerCap   |=====================           |
    2658.996     1290     993.5       52    SwPowerCap   |=====================           |
    2709.973     1297     994.2       53    SwPowerCap   |=====================           |
    2761.737     1297     994.2       53    SwPowerCap   |=====================           |
    2812.448     1305     994.6       53    SwPowerCap   |=====================           |
    2863.078     1305     994.6       53    SwPowerCap   |=====================           |
    2913.898     1290     994.5       52    SwPowerCap   |=====================           |
    2964.674     1290     994.5       52    SwPowerCap   |=====================           |
    3015.226     1297     995.0       53    SwPowerCap   |=====================           |
    3066.242     1297     995.0       53    SwPowerCap   |=====================           |
    3116.647     1297     993.6       53    SwPowerCap   |=====================           |
    3167.181     1297     993.6       53    SwPowerCap   |=====================           |
    3218.130     1297     993.5       53    SwPowerCap   |=====================           |
    3268.760     1297     993.5       53    SwPowerCap   |=====================           |
    3319.324     1290     994.1       53    SwPowerCap   |=====================           |
    3370.089     1312     994.1       53    SwPowerCap   |=====================           |
    3421.215     1312     993.4       53    SwPowerCap   |=====================           |
    3471.616     1297     993.4       53    SwPowerCap   |=====================           |
    3521.871     1297     993.5       53    SwPowerCap   |=====================           |
    3572.350     1290     992.6       53    SwPowerCap   |=====================           |
    3622.905     1290     992.6       53    SwPowerCap   |=====================           |
    3673.617     1290     992.4       53    SwPowerCap   |=====================           |
    3724.330     1290     992.4       53    SwPowerCap   |=====================           |
    3774.851     1297     992.3       53    SwPowerCap   |=====================           |
    3825.525     1297     992.3       53    SwPowerCap   |=====================           |
    3876.294     1312     992.5       53    SwPowerCap   |=====================           |
    3927.102     1312     992.5       53    SwPowerCap   |=====================           |
Average Runtime: 199.308 us
Average Throughput: 1379.16 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 4099.510 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4059 J (avg 990.3 W over window)
SM Clock: avg 1223.5 MHz sd 148.5 MHz min 1102 MHz max 1965 MHz
Power: avg 886.8 W min 238.809 W max 1007.63 W
Temp: avg 50.0 C min 35 C max 53 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.265     1965     238.8       35          none   |================================|
      51.922     1965     244.4       35          none   |================================|
     102.686     1965     244.4       35          none   |================================|
     153.682     1177     336.7       43    SwPowerCap   |===================             |
     204.482     1177     336.7       43    SwPowerCap   |===================             |
     255.467     1237     413.1       45    SwPowerCap   |====================            |
     306.233     1237     413.1       45    SwPowerCap   |====================            |
     357.204     1267     488.7       47    SwPowerCap   |=====================           |
     407.979     1267     488.7       47    SwPowerCap   |=====================           |
     458.974     1245     568.0       48    SwPowerCap   |====================            |
     509.745     1102     568.0       48    SwPowerCap   |==================              |
     560.813     1102     640.6       48    SwPowerCap   |==================              |
     611.540     1192     640.6       48    SwPowerCap   |===================             |
     662.616     1192     712.3       48    SwPowerCap   |===================             |
     713.356     1177     783.4       49    SwPowerCap   |===================             |
     792.739     1177     783.4       49    SwPowerCap   |===================             |
     843.805     1185     858.7       49    SwPowerCap   |===================             |
     894.613     1185     858.7       49    SwPowerCap   |===================             |
     945.565     1200     932.6       50    SwPowerCap   |====================            |
     996.320     1200     932.6       50    SwPowerCap   |====================            |
    1047.247     1185    1007.6       50    SwPowerCap   |===================             |
    1098.028     1185    1007.6       50    SwPowerCap   |===================             |
    1149.073     1177     997.6       50    SwPowerCap   |===================             |
    1199.998     1177     997.6       50    SwPowerCap   |===================             |
    1250.980     1177     995.3       50    SwPowerCap   |===================             |
    1301.741     1177     995.3       50    SwPowerCap   |===================             |
    1352.643     1192     990.5       50    SwPowerCap   |===================             |
    1403.408     1192     990.5       50    SwPowerCap   |===================             |
    1454.388     1215     987.9       51    SwPowerCap   |====================            |
    1505.161     1215     987.9       51    SwPowerCap   |====================            |
    1556.225     1192     986.8       51    SwPowerCap   |===================             |
    1606.982     1192     986.8       51    SwPowerCap   |===================             |
    1658.050     1215     990.8       51    SwPowerCap   |====================            |
    1708.819     1215     990.8       51    SwPowerCap   |====================            |
    1759.850     1192     992.1       51    SwPowerCap   |===================             |
    1810.622     1177     992.1       51    SwPowerCap   |===================             |
    1861.633     1177     992.2       51    SwPowerCap   |===================             |
    1912.419     1192     992.2       51    SwPowerCap   |===================             |
    1963.389     1192     991.5       51    SwPowerCap   |===================             |
    2014.159     1200     991.9       51    SwPowerCap   |====================            |
    2065.097     1200     991.9       51    SwPowerCap   |====================            |
    2115.853     1215     991.0       51    SwPowerCap   |====================            |
    2166.844     1215     991.0       51    SwPowerCap   |====================            |
    2217.787     1177     991.9       51    SwPowerCap   |===================             |
    2268.743     1177     991.9       51    SwPowerCap   |===================             |
    2319.512     1177     989.7       51    SwPowerCap   |===================             |
    2370.435     1177     989.7       51    SwPowerCap   |===================             |
    2421.164     1207     989.1       52    SwPowerCap   |====================            |
    2472.180     1207     989.1       52    SwPowerCap   |====================            |
    2522.951     1200     990.0       52    SwPowerCap   |====================            |
    2573.994     1200     990.0       52    SwPowerCap   |====================            |
    2624.777     1170     989.9       52    SwPowerCap   |===================             |
    2675.855     1170     989.9       52    SwPowerCap   |===================             |
    2726.611     1185     988.9       52    SwPowerCap   |===================             |
    2777.664     1185     988.9       52    SwPowerCap   |===================             |
    2828.412     1222     988.7       52    SwPowerCap   |====================            |
    2879.425     1222     988.7       52    SwPowerCap   |====================            |
    2930.208     1170     989.8       52    SwPowerCap   |===================             |
    2981.260     1170     989.8       52    SwPowerCap   |===================             |
    3032.032     1200     989.0       52    SwPowerCap   |====================            |
    3082.970     1200     989.0       52    SwPowerCap   |====================            |
    3133.733     1215     988.3       52    SwPowerCap   |====================            |
    3183.778     1215     988.3       52    SwPowerCap   |====================            |
    3234.539     1192     988.0       52    SwPowerCap   |===================             |
    3285.522     1192     988.0       52    SwPowerCap   |===================             |
    3336.298     1215     990.0       52    SwPowerCap   |====================            |
    3387.226     1215     990.0       52    SwPowerCap   |====================            |
    3437.974     1200     989.9       52    SwPowerCap   |====================            |
    3488.967     1200     989.9       52    SwPowerCap   |====================            |
    3539.751     1222     989.1       52    SwPowerCap   |====================            |
    3590.773     1222     989.1       52    SwPowerCap   |====================            |
    3641.542     1170     989.7       52    SwPowerCap   |===================             |
    3692.574     1170     989.7       52    SwPowerCap   |===================             |
    3743.356     1200     990.5       53    SwPowerCap   |====================            |
    3794.328     1200     990.5       53    SwPowerCap   |====================            |
    3845.112     1185     990.9       52    SwPowerCap   |===================             |
    3896.057     1185     990.9       52    SwPowerCap   |===================             |
    3946.920     1207     990.1       53    SwPowerCap   |====================            |
    3997.786     1207     990.1       53    SwPowerCap   |====================            |
    4048.678     1170     990.9       53    SwPowerCap   |===================             |
Average Runtime: 204.896 us
Average Throughput: 1341.55 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 4072.349 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4040 J (avg 992.1 W over window)
SM Clock: avg 1278.2 MHz sd 130.3 MHz min 1207 MHz max 1965 MHz
Power: avg 892.6 W min 236.369 W max 1006.86 W
Temp: avg 46.3 C min 30 C max 49 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.251     1965     236.4       30          none   |================================|
      51.989     1965     236.4       30          none   |================================|
     102.998     1822     294.3       31          none   |==============================  |
     153.761     1357     294.3       31          none   |======================          |
     204.755     1357     380.8       39    SwPowerCap   |======================          |
     255.466     1327     380.8       39    SwPowerCap   |======================          |
     307.552     1327     457.8       41    SwPowerCap   |======================          |
     358.474     1327     537.4       44    SwPowerCap   |======================          |
     409.487     1327     537.4       44    SwPowerCap   |======================          |
     460.231     1312     614.9       44    SwPowerCap   |=====================           |
     511.112     1312     614.9       44    SwPowerCap   |=====================           |
     561.850     1207     687.4       45    SwPowerCap   |====================            |
     612.859     1207     687.4       45    SwPowerCap   |====================            |
     663.629     1237     759.4       45    SwPowerCap   |====================            |
     714.636     1237     759.4       45    SwPowerCap   |====================            |
     765.407     1275     818.3       45    SwPowerCap   |=====================           |
     816.301     1275     818.3       45    SwPowerCap   |=====================           |
     867.105     1260     907.7       46    SwPowerCap   |=====================           |
     917.978     1260     907.7       46    SwPowerCap   |=====================           |
     968.750     1260     981.9       46    SwPowerCap   |=====================           |
    1019.808     1260     981.9       46    SwPowerCap   |=====================           |
    1070.701     1260    1006.9       46    SwPowerCap   |=====================           |
    1121.813     1260    1006.9       46    SwPowerCap   |=====================           |
    1172.550     1237     998.2       47    SwPowerCap   |====================            |
    1223.633     1237     998.2       47    SwPowerCap   |====================            |
    1274.418     1237     997.2       47    SwPowerCap   |====================            |
    1324.461     1237     997.2       47    SwPowerCap   |====================            |
    1375.307     1237     990.1       47    SwPowerCap   |====================            |
    1426.329     1237     990.1       47    SwPowerCap   |====================            |
    1477.111     1245     986.8       47    SwPowerCap   |====================            |
    1528.055     1245     986.8       47    SwPowerCap   |====================            |
    1578.806     1275     987.8       47    SwPowerCap   |=====================           |
    1629.803     1275     987.8       47    SwPowerCap   |=====================           |
    1680.566     1237     991.6       47    SwPowerCap   |====================            |
    1731.607     1237     991.6       47    SwPowerCap   |====================            |
    1782.350     1237     992.0       47    SwPowerCap   |====================            |
    1833.302     1237     992.0       47    SwPowerCap   |====================            |
    1884.076     1237     991.1       48    SwPowerCap   |====================            |
    1935.106     1237     991.1       48    SwPowerCap   |====================            |
    1985.848     1237     990.0       48    SwPowerCap   |====================            |
    2035.879     1237     990.0       48    SwPowerCap   |====================            |
    2086.641     1275     990.9       48    SwPowerCap   |=====================           |
    2137.718     1275     990.9       48    SwPowerCap   |=====================           |
    2188.471     1237     991.3       48    SwPowerCap   |====================            |
    2239.539     1237     991.3       48    SwPowerCap   |====================            |
    2290.319     1237     991.6       48    SwPowerCap   |====================            |
    2341.390     1237     991.6       48    SwPowerCap   |====================            |
    2392.314     1237     991.5       48    SwPowerCap   |====================            |
    2443.342     1237     991.5       48    SwPowerCap   |====================            |
    2494.103     1245     991.2       48    SwPowerCap   |====================            |
    2544.976     1245     991.2       48    SwPowerCap   |====================            |
    2595.745     1237     991.7       48    SwPowerCap   |====================            |
    2646.710     1237     991.7       48    SwPowerCap   |====================            |
    2697.495     1237     991.3       48    SwPowerCap   |====================            |
    2748.500     1237     991.3       48    SwPowerCap   |====================            |
    2799.218     1237     991.4       48    SwPowerCap   |====================            |
    2850.124     1237     991.4       48    SwPowerCap   |====================            |
    2900.857     1237     991.7       48    SwPowerCap   |====================            |
    2951.732     1237     991.7       48    SwPowerCap   |====================            |
    3002.581     1237     991.9       48    SwPowerCap   |====================            |
    3053.501     1237     991.9       48    SwPowerCap   |====================            |
    3104.353     1275     990.8       49    SwPowerCap   |=====================           |
    3155.286     1275     990.8       49    SwPowerCap   |=====================           |
    3206.189     1237     991.1       49    SwPowerCap   |====================            |
    3258.057     1237     991.1       49    SwPowerCap   |====================            |
    3308.975     1237     990.6       49    SwPowerCap   |====================            |
    3359.969     1237     992.2       49    SwPowerCap   |====================            |
    3410.815     1237     992.2       49    SwPowerCap   |====================            |
    3461.749     1245     992.0       49    SwPowerCap   |====================            |
    3512.518     1245     992.0       49    SwPowerCap   |====================            |
    3563.428     1237     991.1       49    SwPowerCap   |====================            |
    3614.295     1237     991.1       49    SwPowerCap   |====================            |
    3665.246     1237     989.2       49    SwPowerCap   |====================            |
    3716.162     1237     989.2       49    SwPowerCap   |====================            |
    3766.971     1237     989.4       49    SwPowerCap   |====================            |
    3817.903     1237     989.4       49    SwPowerCap   |====================            |
    3868.706     1237     989.5       49    SwPowerCap   |====================            |
    3919.618     1237     989.5       49    SwPowerCap   |====================            |
    3970.414     1275     989.3       49    SwPowerCap   |=====================           |
    4021.308     1275     989.3       49    SwPowerCap   |=====================           |
Average Runtime: 202.464 us
Average Throughput: 1357.66 TFLOP/s
```

</details>

### 16384x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 4096 * 4096
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3915.420 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3845 J (avg 982.2 W over window)
SM Clock: avg 1340.9 MHz sd 130.8 MHz min 1177 MHz max 1965 MHz
Power: avg 884.2 W min 245.772 W max 1020.44 W
Temp: avg 49.5 C min 35 C max 51 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.210     1965     245.8       35          none   |================================|
      51.950     1965     256.8       35          none   |================================|
     102.805     1965     256.8       35          none   |================================|
     153.652     1440     355.1       45    SwPowerCap   |=======================         |
     204.521     1440     355.1       45    SwPowerCap   |=======================         |
     255.393     1372     434.6       46    SwPowerCap   |======================          |
     306.252     1372     434.6       46    SwPowerCap   |======================          |
     357.090     1372     514.9       47    SwPowerCap   |======================          |
     408.020     1372     514.9       47    SwPowerCap   |======================          |
     458.905     1372     595.4       48    SwPowerCap   |======================          |
     509.777     1372     595.4       48    SwPowerCap   |======================          |
     560.654     1177     666.7       49    SwPowerCap   |===================             |
     611.521     1177     666.7       49    SwPowerCap   |===================             |
     662.386     1305     735.9       48    SwPowerCap   |=====================           |
     713.252     1305     735.9       48    SwPowerCap   |=====================           |
     764.114     1297     809.0       49    SwPowerCap   |=====================           |
     814.928     1297     809.0       49    SwPowerCap   |=====================           |
     865.716     1335     884.5       49    SwPowerCap   |======================          |
     916.460     1335     884.5       49    SwPowerCap   |======================          |
     967.226     1342     961.4       50    SwPowerCap   |======================          |
    1018.172     1342     961.4       50    SwPowerCap   |======================          |
    1068.974     1335    1020.4       50    SwPowerCap   |======================          |
    1119.837     1335    1020.4       50    SwPowerCap   |======================          |
    1170.672     1320    1006.9       50    SwPowerCap   |=====================           |
    1221.515     1320    1006.9       50    SwPowerCap   |=====================           |
    1272.372     1282     999.0       50    SwPowerCap   |=====================           |
    1323.248     1282     999.0       50    SwPowerCap   |=====================           |
    1374.098     1327     992.0       50    SwPowerCap   |======================          |
    1424.969     1327     992.0       50    SwPowerCap   |======================          |
    1475.851     1327     987.2       50    SwPowerCap   |======================          |
    1526.726     1335     987.2       50    SwPowerCap   |======================          |
    1577.585     1335     986.0       51    SwPowerCap   |======================          |
    1628.442     1305     993.1       51    SwPowerCap   |=====================           |
    1679.307     1305     993.1       51    SwPowerCap   |=====================           |
    1730.190     1305     992.7       50    SwPowerCap   |=====================           |
    1781.063     1305     992.7       50    SwPowerCap   |=====================           |
    1831.837     1305     991.0       51    SwPowerCap   |=====================           |
    1882.661     1305     991.0       51    SwPowerCap   |=====================           |
    1933.400     1305     989.2       51    SwPowerCap   |=====================           |
    1984.276     1305     989.2       51    SwPowerCap   |=====================           |
    2035.102     1297     987.6       51    SwPowerCap   |=====================           |
    2085.849     1297     987.6       51    SwPowerCap   |=====================           |
    2136.740     1297     986.8       51    SwPowerCap   |=====================           |
    2187.543     1297     986.8       51    SwPowerCap   |=====================           |
    2238.338     1305     984.7       51    SwPowerCap   |=====================           |
    2289.164     1305     984.7       51    SwPowerCap   |=====================           |
    2339.963     1305     984.5       51    SwPowerCap   |=====================           |
    2390.782     1305     984.5       51    SwPowerCap   |=====================           |
    2441.652     1312     985.2       51    SwPowerCap   |=====================           |
    2492.486     1312     985.2       51    SwPowerCap   |=====================           |
    2543.386     1305     985.1       51    SwPowerCap   |=====================           |
    2594.210     1305     985.1       51    SwPowerCap   |=====================           |
    2645.011     1305     984.7       51    SwPowerCap   |=====================           |
    2695.770     1305     984.7       51    SwPowerCap   |=====================           |
    2746.505     1312     985.5       51    SwPowerCap   |=====================           |
    2797.253     1312     985.5       51    SwPowerCap   |=====================           |
    2847.899     1305     986.4       51    SwPowerCap   |=====================           |
    2898.668     1305     986.4       51    SwPowerCap   |=====================           |
    2949.388     1305     985.8       51    SwPowerCap   |=====================           |
    3000.325     1305     985.8       51    SwPowerCap   |=====================           |
    3051.112     1312     985.6       51    SwPowerCap   |=====================           |
    3101.952     1312     985.6       51    SwPowerCap   |=====================           |
    3152.782     1305     985.2       51    SwPowerCap   |=====================           |
    3203.650     1305     985.2       51    SwPowerCap   |=====================           |
    3254.491     1335     986.6       51    SwPowerCap   |======================          |
    3305.343     1335     986.6       51    SwPowerCap   |======================          |
    3356.222     1305     988.4       51    SwPowerCap   |=====================           |
    3407.143     1305     988.4       51    SwPowerCap   |=====================           |
    3457.980     1305     988.2       51    SwPowerCap   |=====================           |
    3508.858     1305     988.2       51    SwPowerCap   |=====================           |
    3559.723     1305     987.1       51    SwPowerCap   |=====================           |
    3610.594     1305     987.1       51    SwPowerCap   |=====================           |
    3661.464     1305     986.5       51    SwPowerCap   |=====================           |
    3712.323     1305     986.5       51    SwPowerCap   |=====================           |
    3763.198     1305     985.1       51    SwPowerCap   |=====================           |
    3814.072     1305     985.1       51    SwPowerCap   |=====================           |
    3864.855     1312     985.4       51    SwPowerCap   |=====================           |
Average Runtime: 389.684 us
Average Throughput: 1410.77 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3859.751 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3817 J (avg 989.1 W over window)
SM Clock: avg 1367.8 MHz sd 101.8 MHz min 1290 MHz max 1965 MHz
Power: avg 883.3 W min 242.86 W max 1008.22 W
Temp: avg 49.7 C min 35 C max 51 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.124     1965     242.9       35          none   |================================|
      51.785     1965     242.9       35          none   |================================|
     102.549     1477     289.7       45          none   |========================        |
     153.344     1477     289.7       45          none   |========================        |
     204.115     1372     371.2       46    SwPowerCap   |======================          |
     254.882     1372     371.2       46    SwPowerCap   |======================          |
     305.668     1402     452.5       47    SwPowerCap   |=======================         |
     356.462     1402     452.5       47    SwPowerCap   |=======================         |
     407.244     1402     529.0       48    SwPowerCap   |=======================         |
     458.025     1402     529.0       48    SwPowerCap   |=======================         |
     508.807     1290     603.6       48    SwPowerCap   |=====================           |
     559.591     1365     603.6       48    SwPowerCap   |======================          |
     610.367     1365     673.1       49    SwPowerCap   |======================          |
     661.149     1342     673.1       49    SwPowerCap   |======================          |
     711.877     1342     748.9       49    SwPowerCap   |======================          |
     762.614     1342     824.1       49    SwPowerCap   |======================          |
     813.286     1342     824.1       49    SwPowerCap   |======================          |
     864.035     1342     899.3       50    SwPowerCap   |======================          |
     914.757     1342     899.3       50    SwPowerCap   |======================          |
     965.499     1342     974.6       50    SwPowerCap   |======================          |
    1016.271     1342     974.6       50    SwPowerCap   |======================          |
    1067.043     1365    1008.2       50    SwPowerCap   |======================          |
    1117.825     1365    1008.2       50    SwPowerCap   |======================          |
    1168.624     1342     997.5       50    SwPowerCap   |======================          |
    1219.394     1342     997.5       50    SwPowerCap   |======================          |
    1270.173     1342     994.3       50    SwPowerCap   |======================          |
    1320.971     1342     994.3       50    SwPowerCap   |======================          |
    1371.775     1327     990.0       50    SwPowerCap   |======================          |
    1422.577     1327     990.0       50    SwPowerCap   |======================          |
    1473.370     1372     989.7       51    SwPowerCap   |======================          |
    1524.170     1372     989.7       51    SwPowerCap   |======================          |
    1574.973     1380     994.6       51    SwPowerCap   |======================          |
    1625.769     1380     994.6       51    SwPowerCap   |======================          |
    1676.583     1342     994.7       51    SwPowerCap   |======================          |
    1727.328     1342     994.7       51    SwPowerCap   |======================          |
    1778.069     1342     994.6       51    SwPowerCap   |======================          |
    1828.749     1342     994.6       51    SwPowerCap   |======================          |
    1879.596     1342     994.4       51    SwPowerCap   |======================          |
    1930.310     1342     994.4       51    SwPowerCap   |======================          |
    1981.030     1342     994.2       51    SwPowerCap   |======================          |
    2031.809     1342     994.2       51    SwPowerCap   |======================          |
    2082.599     1342     995.5       51    SwPowerCap   |======================          |
    2133.363     1342     995.5       51    SwPowerCap   |======================          |
    2184.131     1342     994.7       51    SwPowerCap   |======================          |
    2234.924     1342     994.7       51    SwPowerCap   |======================          |
    2285.705     1342     994.1       51    SwPowerCap   |======================          |
    2336.490     1342     994.1       51    SwPowerCap   |======================          |
    2387.302     1342     993.7       51    SwPowerCap   |======================          |
    2438.076     1342     993.7       51    SwPowerCap   |======================          |
    2488.874     1342     993.8       51    SwPowerCap   |======================          |
    2539.665     1342     993.8       51    SwPowerCap   |======================          |
    2590.476     1342     993.9       51    SwPowerCap   |======================          |
    2641.250     1342     993.9       51    SwPowerCap   |======================          |
    2692.033     1342     992.4       51    SwPowerCap   |======================          |
    2742.763     1342     992.4       51    SwPowerCap   |======================          |
    2793.517     1342     991.9       51    SwPowerCap   |======================          |
    2844.186     1342     991.9       51    SwPowerCap   |======================          |
    2894.863     1342     992.0       51    SwPowerCap   |======================          |
    2945.594     1342     992.0       51    SwPowerCap   |======================          |
    2996.313     1342     992.1       51    SwPowerCap   |======================          |
    3047.129     1342     992.1       51    SwPowerCap   |======================          |
    3097.901     1342     992.1       51    SwPowerCap   |======================          |
    3148.683     1342     992.1       51    SwPowerCap   |======================          |
    3199.463     1342     992.1       51    SwPowerCap   |======================          |
    3250.251     1342     992.1       51    SwPowerCap   |======================          |
    3301.046     1342     992.4       51    SwPowerCap   |======================          |
    3351.858     1342     992.4       51    SwPowerCap   |======================          |
    3402.689     1342     992.5       51    SwPowerCap   |======================          |
    3453.512     1342     992.5       51    SwPowerCap   |======================          |
    3504.303     1342     992.7       51    SwPowerCap   |======================          |
    3555.121     1342     992.7       51    SwPowerCap   |======================          |
    3605.922     1342     992.9       51    SwPowerCap   |======================          |
    3656.723     1342     992.9       51    SwPowerCap   |======================          |
    3707.523     1342     992.8       51    SwPowerCap   |======================          |
    3758.264     1342     992.8       51    SwPowerCap   |======================          |
    3809.007     1342     992.9       51    SwPowerCap   |======================          |
Average Runtime: 385.246 us
Average Throughput: 1427.02 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3817.298 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3824 J (avg 1001.9 W over window)
SM Clock: avg 1366.7 MHz sd 124.1 MHz min 1305 MHz max 1965 MHz
Power: avg 890.8 W min 253.371 W max 1013.9 W
Temp: avg 57.9 C min 43 C max 60 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.180     1965     253.4       43          none   |================================|
      51.918     1965     301.9       43          none   |================================|
     102.840     1965     301.9       43          none   |================================|
     153.689     1440     376.0       53    SwPowerCap   |=======================         |
     204.560     1440     376.0       53    SwPowerCap   |=======================         |
     255.498     1350     459.6       54    SwPowerCap   |======================          |
     306.428     1350     459.6       54    SwPowerCap   |======================          |
     357.366     1402     527.7       56    SwPowerCap   |=======================         |
     408.372     1402     527.7       56    SwPowerCap   |=======================         |
     459.298     1312     607.0       57    SwPowerCap   |=====================           |
     510.243     1312     607.0       57    SwPowerCap   |=====================           |
     561.196     1305     685.8       57    SwPowerCap   |=====================           |
     612.147     1305     685.8       57    SwPowerCap   |=====================           |
     663.091     1327     744.4       57    SwPowerCap   |======================          |
     713.992     1327     744.4       57    SwPowerCap   |======================          |
     764.982     1342     820.9       57    SwPowerCap   |======================          |
     815.836     1342     820.9       57    SwPowerCap   |======================          |
     866.790     1350     894.5       58    SwPowerCap   |======================          |
     917.567     1350     894.5       58    SwPowerCap   |======================          |
     968.415     1350     982.8       58    SwPowerCap   |======================          |
    1019.273     1350     982.8       58    SwPowerCap   |======================          |
    1070.076     1327    1013.9       58    SwPowerCap   |======================          |
    1121.021     1327    1013.9       58    SwPowerCap   |======================          |
    1171.878     1342    1000.2       58    SwPowerCap   |======================          |
    1222.766     1342    1000.2       58    SwPowerCap   |======================          |
    1273.688     1342    1000.3       58    SwPowerCap   |======================          |
    1324.629     1342    1000.3       58    SwPowerCap   |======================          |
    1375.536     1327     994.8       59    SwPowerCap   |======================          |
    1426.414     1327     994.8       59    SwPowerCap   |======================          |
    1477.349     1342     992.6       59    SwPowerCap   |======================          |
    1528.208     1342     992.6       59    SwPowerCap   |======================          |
    1579.084     1342     995.3       59    SwPowerCap   |======================          |
    1629.813     1342     995.3       59    SwPowerCap   |======================          |
    1680.783     1350     997.2       59    SwPowerCap   |======================          |
    1731.534     1350     997.2       59    SwPowerCap   |======================          |
    1782.622     1342     998.1       59    SwPowerCap   |======================          |
    1833.404     1342     998.1       59    SwPowerCap   |======================          |
    1884.373     1327     996.2       59    SwPowerCap   |======================          |
    1935.169     1327     996.2       59    SwPowerCap   |======================          |
    1986.105     1350     995.4       59    SwPowerCap   |======================          |
    2036.927     1350     995.4       59    SwPowerCap   |======================          |
    2087.833     1342     993.9       59    SwPowerCap   |======================          |
    2138.567     1342     993.9       59    SwPowerCap   |======================          |
    2189.565     1327     994.5       59    SwPowerCap   |======================          |
    2240.323     1327     994.5       59    SwPowerCap   |======================          |
    2291.367     1350     995.2       59    SwPowerCap   |======================          |
    2342.173     1350     995.2       59    SwPowerCap   |======================          |
    2393.256     1327     994.4       59    SwPowerCap   |======================          |
    2444.021     1327     994.4       59    SwPowerCap   |======================          |
    2495.069     1342     994.3       59    SwPowerCap   |======================          |
    2545.848     1342     994.3       59    SwPowerCap   |======================          |
    2596.927     1342     993.7       59    SwPowerCap   |======================          |
    2647.687     1342     993.7       59    SwPowerCap   |======================          |
    2698.684     1335     993.4       60    SwPowerCap   |======================          |
    2749.508     1335     993.4       60    SwPowerCap   |======================          |
    2800.505     1327     993.3       60    SwPowerCap   |======================          |
    2851.359     1327     993.3       60    SwPowerCap   |======================          |
    2902.186     1327     993.6       60    SwPowerCap   |======================          |
    2953.012     1342     993.6       60    SwPowerCap   |======================          |
    3003.820     1342     993.6       60    SwPowerCap   |======================          |
    3054.565     1342     993.2       60    SwPowerCap   |======================          |
    3105.498     1342     993.2       60    SwPowerCap   |======================          |
    3156.358     1342     993.4       60    SwPowerCap   |======================          |
    3207.268     1342     993.4       60    SwPowerCap   |======================          |
    3258.181     1327     993.5       60    SwPowerCap   |======================          |
    3309.140     1327     993.5       60    SwPowerCap   |======================          |
    3360.028     1342     993.6       60    SwPowerCap   |======================          |
    3410.946     1342     993.6       60    SwPowerCap   |======================          |
    3461.829     1342     993.4       60    SwPowerCap   |======================          |
    3512.784     1342     993.4       60    SwPowerCap   |======================          |
    3563.690     1342     993.6       60    SwPowerCap   |======================          |
    3614.564     1342     993.6       60    SwPowerCap   |======================          |
    3665.491     1327     993.6       60    SwPowerCap   |======================          |
    3716.451     1327     993.6       60    SwPowerCap   |======================          |
    3766.490     1350     993.0       60    SwPowerCap   |======================          |
Average Runtime: 382.019 us
Average Throughput: 1439.08 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3765.470 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3668 J (avg 974.3 W over window)
SM Clock: avg 1386.7 MHz sd 107.1 MHz min 1290 MHz max 1965 MHz
Power: avg 880.7 W min 237.658 W max 1001.96 W
Temp: avg 43.5 C min 29 C max 45 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.311     1965     237.7       29          none   |================================|
      52.738     1965     237.7       29          none   |================================|
     103.759     1627     313.9       38          none   |==========================      |
     154.612     1627     313.9       38          none   |==========================      |
     205.483     1410     389.4       40    SwPowerCap   |=======================         |
     256.352     1410     389.4       40    SwPowerCap   |=======================         |
     307.207     1417     453.9       42    SwPowerCap   |=======================         |
     358.026     1417     453.9       42    SwPowerCap   |=======================         |
     408.912     1387     550.2       43    SwPowerCap   |=======================         |
     459.763     1387     550.2       43    SwPowerCap   |=======================         |
     510.843     1290     625.3       43    SwPowerCap   |=====================           |
     561.741     1290     625.3       43    SwPowerCap   |=====================           |
     612.673     1350     695.9       43    SwPowerCap   |======================          |
     663.633     1350     695.9       43    SwPowerCap   |======================          |
     714.529     1357     770.5       43    SwPowerCap   |======================          |
     765.407     1357     770.5       43    SwPowerCap   |======================          |
     816.343     1357     832.0       43    SwPowerCap   |======================          |
     867.281     1357     832.0       43    SwPowerCap   |======================          |
     918.196     1357     920.6       44    SwPowerCap   |======================          |
     970.164     1357     920.6       44    SwPowerCap   |======================          |
    1020.981     1357     997.1       44    SwPowerCap   |======================          |
    1071.778     1357     997.1       44    SwPowerCap   |======================          |
    1122.725     1357    1002.0       44    SwPowerCap   |======================          |
    1173.451     1357    1002.0       44    SwPowerCap   |======================          |
    1224.219     1357     999.2       44    SwPowerCap   |======================          |
    1274.984     1357     999.2       44    SwPowerCap   |======================          |
    1325.678     1380     992.1       44    SwPowerCap   |======================          |
    1376.664     1380     992.1       44    SwPowerCap   |======================          |
    1427.307     1357     988.1       44    SwPowerCap   |======================          |
    1478.111     1357     988.1       44    SwPowerCap   |======================          |
    1528.937     1357     984.4       44    SwPowerCap   |======================          |
    1579.734     1372     984.4       44    SwPowerCap   |======================          |
    1630.585     1372     990.2       44    SwPowerCap   |======================          |
    1681.398     1372     991.9       44    SwPowerCap   |======================          |
    1732.255     1372     991.9       44    SwPowerCap   |======================          |
    1783.137     1372     993.1       44    SwPowerCap   |======================          |
    1833.999     1372     993.1       44    SwPowerCap   |======================          |
    1884.812     1372     992.1       44    SwPowerCap   |======================          |
    1935.662     1372     992.1       44    SwPowerCap   |======================          |
    1986.646     1357     990.7       44    SwPowerCap   |======================          |
    2037.488     1357     990.7       44    SwPowerCap   |======================          |
    2088.277     1357     990.3       45    SwPowerCap   |======================          |
    2139.139     1357     990.3       45    SwPowerCap   |======================          |
    2189.854     1357     991.5       45    SwPowerCap   |======================          |
    2240.608     1357     991.5       45    SwPowerCap   |======================          |
    2291.337     1357     992.0       45    SwPowerCap   |======================          |
    2342.106     1357     992.0       45    SwPowerCap   |======================          |
    2392.936     1380     991.6       44    SwPowerCap   |======================          |
    2443.715     1380     991.6       44    SwPowerCap   |======================          |
    2494.538     1357     991.9       44    SwPowerCap   |======================          |
    2545.341     1357     991.9       44    SwPowerCap   |======================          |
    2596.202     1380     991.9       45    SwPowerCap   |======================          |
    2647.044     1380     991.9       45    SwPowerCap   |======================          |
    2697.858     1380     991.9       45    SwPowerCap   |======================          |
    2748.724     1380     991.9       45    SwPowerCap   |======================          |
    2799.540     1357     991.7       45    SwPowerCap   |======================          |
    2850.395     1357     991.7       45    SwPowerCap   |======================          |
    2901.237     1357     992.0       45    SwPowerCap   |======================          |
    2952.163     1357     992.0       45    SwPowerCap   |======================          |
    3003.018     1357     992.3       45    SwPowerCap   |======================          |
    3053.884     1357     992.3       45    SwPowerCap   |======================          |
    3104.654     1357     993.0       45    SwPowerCap   |======================          |
    3155.504     1357     993.0       45    SwPowerCap   |======================          |
    3206.282     1357     992.6       45    SwPowerCap   |======================          |
    3257.106     1357     992.6       45    SwPowerCap   |======================          |
    3307.864     1357     993.9       45    SwPowerCap   |======================          |
    3358.622     1357     993.9       45    SwPowerCap   |======================          |
    3409.433     1357     992.9       45    SwPowerCap   |======================          |
    3460.217     1357     992.9       45    SwPowerCap   |======================          |
    3511.069     1357     992.4       45    SwPowerCap   |======================          |
    3561.935     1357     992.4       45    SwPowerCap   |======================          |
    3612.784     1357     992.3       45    SwPowerCap   |======================          |
    3663.660     1357     992.3       45    SwPowerCap   |======================          |
    3714.459     1357     991.8       45    SwPowerCap   |======================          |
Average Runtime: 377.19 us
Average Throughput: 1457.5 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 72 / 76, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 72: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 76: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3913.751 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3922 J (avg 1002.2 W over window)
SM Clock: avg 1405.5 MHz sd 113.7 MHz min 1365 MHz max 1965 MHz
Power: avg 883.9 W min 247.74 W max 1014.11 W
Temp: avg 48.6 C min 33 C max 51 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.256     1965     247.7       33          none   |================================|
      51.950     1965     262.4       37          none   |================================|
     102.782     1965     262.4       37          none   |================================|
     153.688     1402     346.6       43    SwPowerCap   |=======================         |
     204.505     1402     346.6       43    SwPowerCap   |=======================         |
     255.448     1410     423.5       45    SwPowerCap   |=======================         |
     306.179     1410     423.5       45    SwPowerCap   |=======================         |
     357.149     1425     505.4       46    SwPowerCap   |=======================         |
     407.881     1425     505.4       46    SwPowerCap   |=======================         |
     458.883     1432     567.9       47    SwPowerCap   |=======================         |
     509.566     1432     567.9       47    SwPowerCap   |=======================         |
     559.720     1365     656.9       47    SwPowerCap   |======================          |
     610.447     1365     656.9       47    SwPowerCap   |======================          |
     661.398     1380     718.1       47    SwPowerCap   |======================          |
     712.139     1380     718.1       47    SwPowerCap   |======================          |
     763.010     1387     788.5       48    SwPowerCap   |=======================         |
     813.749     1387     788.5       48    SwPowerCap   |=======================         |
     864.690     1372     877.4       48    SwPowerCap   |======================          |
     915.420     1372     877.4       48    SwPowerCap   |======================          |
     966.444     1395     936.3       48    SwPowerCap   |=======================         |
    1016.858     1395     936.3       48    SwPowerCap   |=======================         |
    1067.793     1395    1014.1       49    SwPowerCap   |=======================         |
    1118.506     1372    1014.1       49    SwPowerCap   |======================          |
    1169.448     1372    1002.6       49    SwPowerCap   |======================          |
    1220.327     1395    1002.6       49    SwPowerCap   |=======================         |
    1271.413     1395    1000.4       49    SwPowerCap   |=======================         |
    1322.135     1372     994.8       49    SwPowerCap   |======================          |
    1373.215     1372     994.8       49    SwPowerCap   |======================          |
    1423.953     1372     992.7       49    SwPowerCap   |======================          |
    1474.979     1372     992.7       49    SwPowerCap   |======================          |
    1525.703     1395     989.4       49    SwPowerCap   |=======================         |
    1576.706     1395     989.4       49    SwPowerCap   |=======================         |
    1627.514     1395     995.0       50    SwPowerCap   |=======================         |
    1678.469     1395     995.0       50    SwPowerCap   |=======================         |
    1729.226     1387     994.5       50    SwPowerCap   |=======================         |
    1780.180     1387     994.5       50    SwPowerCap   |=======================         |
    1830.881     1372     995.2       50    SwPowerCap   |======================          |
    1880.920     1372     995.2       50    SwPowerCap   |======================          |
    1931.580     1372     996.1       50    SwPowerCap   |======================          |
    1982.519     1372     996.1       50    SwPowerCap   |======================          |
    2033.253     1372     993.9       50    SwPowerCap   |======================          |
    2083.461     1372     993.9       50    SwPowerCap   |======================          |
    2134.127     1372     994.0       50    SwPowerCap   |======================          |
    2185.076     1372     994.0       50    SwPowerCap   |======================          |
    2235.729     1387     992.3       50    SwPowerCap   |=======================         |
    2286.599     1387     992.3       50    SwPowerCap   |=======================         |
    2336.865     1387     994.5       50    SwPowerCap   |=======================         |
    2387.817     1387     994.5       50    SwPowerCap   |=======================         |
    2438.510     1365     993.6       50    SwPowerCap   |======================          |
    2489.386     1365     993.6       50    SwPowerCap   |======================          |
    2540.056     1372     993.2       50    SwPowerCap   |======================          |
    2590.893     1372     993.2       50    SwPowerCap   |======================          |
    2641.570     1372     992.1       50    SwPowerCap   |======================          |
    2692.449     1372     992.1       50    SwPowerCap   |======================          |
    2743.026     1395     992.1       50    SwPowerCap   |=======================         |
    2794.018     1395     992.1       50    SwPowerCap   |=======================         |
    2844.741     1387     991.8       50    SwPowerCap   |=======================         |
    2895.689     1387     991.8       50    SwPowerCap   |=======================         |
    2946.409     1372     990.1       50    SwPowerCap   |======================          |
    2997.276     1372     990.1       50    SwPowerCap   |======================          |
    3048.018     1387     991.2       50    SwPowerCap   |=======================         |
    3098.926     1387     991.2       50    SwPowerCap   |=======================         |
    3149.658     1365     990.1       50    SwPowerCap   |======================          |
    3200.701     1365     990.1       50    SwPowerCap   |======================          |
    3251.465     1387     991.6       50    SwPowerCap   |=======================         |
    3302.459     1387     991.6       50    SwPowerCap   |=======================         |
    3353.251     1372     990.5       50    SwPowerCap   |======================          |
    3404.216     1372     990.5       50    SwPowerCap   |======================          |
    3454.979     1372     990.5       50    SwPowerCap   |======================          |
    3506.901     1372     990.5       50    SwPowerCap   |======================          |
    3557.648     1372     990.8       50    SwPowerCap   |======================          |
    3608.553     1372     990.8       50    SwPowerCap   |======================          |
    3659.367     1372     990.0       51    SwPowerCap   |======================          |
    3710.242     1372     990.0       51    SwPowerCap   |======================          |
    3761.109     1372     990.0       51    SwPowerCap   |======================          |
    3811.987     1372     990.0       51    SwPowerCap   |======================          |
    3862.863     1372     989.3       51    SwPowerCap   |======================          |
Average Runtime: 392.754 us
Average Throughput: 1399.75 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3869.665 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3831 J (avg 990.2 W over window)
SM Clock: avg 1368.3 MHz sd 104.0 MHz min 1252 MHz max 1965 MHz
Power: avg 883.6 W min 251.735 W max 1004.06 W
Temp: avg 54.9 C min 41 C max 57 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.170     1965     251.7       41          none   |================================|
      51.553     1965     251.7       41          none   |================================|
     102.593     1507     312.3       46    SwPowerCap   |=========================       |
     153.405     1507     312.3       46    SwPowerCap   |=========================       |
     204.497     1357     391.4       51    SwPowerCap   |======================          |
     255.296     1357     391.4       51    SwPowerCap   |======================          |
     306.186     1372     467.9       52    SwPowerCap   |======================          |
     356.913     1372     467.9       52    SwPowerCap   |======================          |
     407.928     1372     546.9       53    SwPowerCap   |======================          |
     459.731     1372     546.9       53    SwPowerCap   |======================          |
     509.780     1305     635.4       54    SwPowerCap   |=====================           |
     560.547     1305     635.4       54    SwPowerCap   |=====================           |
     611.590     1252     707.5       54    SwPowerCap   |====================            |
     662.404     1252     707.5       54    SwPowerCap   |====================            |
     713.380     1305     781.0       54    SwPowerCap   |=====================           |
     764.150     1305     781.0       54    SwPowerCap   |=====================           |
     815.109     1305     841.2       54    SwPowerCap   |=====================           |
     865.903     1305     841.2       54    SwPowerCap   |=====================           |
     916.886     1305     927.1       55    SwPowerCap   |=====================           |
     967.693     1305     927.1       55    SwPowerCap   |=====================           |
    1017.871     1327     987.0       55    SwPowerCap   |======================          |
    1068.561     1327     987.0       55    SwPowerCap   |======================          |
    1119.615     1335    1004.1       55    SwPowerCap   |======================          |
    1170.394     1335    1004.1       55    SwPowerCap   |======================          |
    1221.435     1357     999.4       55    SwPowerCap   |======================          |
    1272.209     1357     999.4       55    SwPowerCap   |======================          |
    1323.040     1357     995.2       55    SwPowerCap   |======================          |
    1373.847     1357     995.2       55    SwPowerCap   |======================          |
    1424.753     1357     990.6       55    SwPowerCap   |======================          |
    1475.632     1357     990.6       55    SwPowerCap   |======================          |
    1526.598     1357     987.4       56    SwPowerCap   |======================          |
    1577.531     1357     987.4       56    SwPowerCap   |======================          |
    1628.459     1365     989.0       56    SwPowerCap   |======================          |
    1681.330     1365     989.0       56    SwPowerCap   |======================          |
    1732.304     1357     989.5       56    SwPowerCap   |======================          |
    1783.133     1357     989.5       56    SwPowerCap   |======================          |
    1834.046     1357     990.1       56    SwPowerCap   |======================          |
    1884.901     1357     990.1       56    SwPowerCap   |======================          |
    1935.864     1357     989.6       56    SwPowerCap   |======================          |
    1986.866     1357     989.6       56    SwPowerCap   |======================          |
    2037.777     1357     988.9       56    SwPowerCap   |======================          |
    2088.739     1357     988.9       56    SwPowerCap   |======================          |
    2139.648     1357     987.5       56    SwPowerCap   |======================          |
    2190.582     1357     987.7       56    SwPowerCap   |======================          |
    2241.453     1357     987.7       56    SwPowerCap   |======================          |
    2292.359     1357     987.8       56    SwPowerCap   |======================          |
    2343.150     1357     987.8       56    SwPowerCap   |======================          |
    2394.055     1357     988.1       56    SwPowerCap   |======================          |
    2446.820     1357     988.1       56    SwPowerCap   |======================          |
    2497.738     1357     988.3       56    SwPowerCap   |======================          |
    2548.547     1357     988.3       56    SwPowerCap   |======================          |
    2599.548     1357     988.0       56    SwPowerCap   |======================          |
    2650.338     1357     988.0       56    SwPowerCap   |======================          |
    2701.247     1357     987.9       56    SwPowerCap   |======================          |
    2752.069     1357     987.9       56    SwPowerCap   |======================          |
    2802.988     1357     988.2       56    SwPowerCap   |======================          |
    2853.787     1357     988.2       56    SwPowerCap   |======================          |
    2904.762     1357     988.2       56    SwPowerCap   |======================          |
    2955.445     1357     988.2       56    SwPowerCap   |======================          |
    3005.487     1357     988.4       56    SwPowerCap   |======================          |
    3056.215     1357     988.4       56    SwPowerCap   |======================          |
    3107.263     1357     988.5       57    SwPowerCap   |======================          |
    3158.036     1357     988.5       57    SwPowerCap   |======================          |
    3209.072     1357     988.7       57    SwPowerCap   |======================          |
    3259.858     1357     988.7       57    SwPowerCap   |======================          |
    3310.844     1357     988.8       57    SwPowerCap   |======================          |
    3361.646     1357     988.8       57    SwPowerCap   |======================          |
    3412.679     1357     989.0       57    SwPowerCap   |======================          |
    3463.442     1357     989.0       57    SwPowerCap   |======================          |
    3513.539     1357     989.2       57    SwPowerCap   |======================          |
    3564.353     1357     989.2       57    SwPowerCap   |======================          |
    3615.445     1357     989.3       57    SwPowerCap   |======================          |
    3666.295     1357     989.3       57    SwPowerCap   |======================          |
    3717.350     1357     989.6       57    SwPowerCap   |======================          |
    3768.164     1357     989.6       57    SwPowerCap   |======================          |
    3819.158     1357     989.7       57    SwPowerCap   |======================          |
Average Runtime: 384.305 us
Average Throughput: 1430.52 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3864.228 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3762 J (avg 973.8 W over window)
SM Clock: avg 1366.8 MHz sd 122.0 MHz min 1290 MHz max 1965 MHz
Power: avg 883.7 W min 241.102 W max 1003.93 W
Temp: avg 48.2 C min 33 C max 51 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.159     1965     241.1       33          none   |================================|
      51.235     1965     273.0       33          none   |================================|
     101.993     1965     273.0       33          none   |================================|
     153.058     1327     357.1       42    SwPowerCap   |======================          |
     203.760     1327     357.1       42    SwPowerCap   |======================          |
     254.804     1357     430.2       43    SwPowerCap   |======================          |
     305.518     1357     430.2       43    SwPowerCap   |======================          |
     356.468     1372     508.3       45    SwPowerCap   |======================          |
     407.196     1372     508.3       45    SwPowerCap   |======================          |
     458.098     1365     588.3       46    SwPowerCap   |======================          |
     508.944     1365     588.3       46    SwPowerCap   |======================          |
     559.922     1290     653.9       47    SwPowerCap   |=====================           |
     610.637     1290     653.9       47    SwPowerCap   |=====================           |
     661.595     1312     736.1       47    SwPowerCap   |=====================           |
     712.331     1312     736.1       47    SwPowerCap   |=====================           |
     763.405     1342     809.8       47    SwPowerCap   |======================          |
     814.151     1342     809.8       47    SwPowerCap   |======================          |
     865.173     1342     884.0       48    SwPowerCap   |======================          |
     915.901     1342     884.0       48    SwPowerCap   |======================          |
     966.953     1342     958.8       48    SwPowerCap   |======================          |
    1017.736     1342     958.8       48    SwPowerCap   |======================          |
    1068.803     1365    1003.9       48    SwPowerCap   |======================          |
    1119.524     1365    1003.9       48    SwPowerCap   |======================          |
    1170.601     1357     998.4       48    SwPowerCap   |======================          |
    1220.860     1357     998.4       48    SwPowerCap   |======================          |
    1271.882     1342     997.2       49    SwPowerCap   |======================          |
    1322.653     1342     997.2       49    SwPowerCap   |======================          |
    1373.540     1342     994.9       49    SwPowerCap   |======================          |
    1424.304     1342     994.9       49    SwPowerCap   |======================          |
    1475.124     1342     990.1       49    SwPowerCap   |======================          |
    1526.081     1342     990.1       49    SwPowerCap   |======================          |
    1576.999     1342     990.3       49    SwPowerCap   |======================          |
    1627.794     1342     990.3       49    SwPowerCap   |======================          |
    1678.699     1342     992.2       49    SwPowerCap   |======================          |
    1729.523     1342     992.2       49    SwPowerCap   |======================          |
    1780.400     1342     993.0       49    SwPowerCap   |======================          |
    1831.319     1342     993.0       49    SwPowerCap   |======================          |
    1881.563     1342     994.2       49    SwPowerCap   |======================          |
    1932.409     1342     994.2       49    SwPowerCap   |======================          |
    1983.251     1342     994.5       50    SwPowerCap   |======================          |
    2034.114     1342     994.5       50    SwPowerCap   |======================          |
    2084.905     1342     991.8       50    SwPowerCap   |======================          |
    2135.717     1342     991.8       50    SwPowerCap   |======================          |
    2186.465     1342     992.3       50    SwPowerCap   |======================          |
    2237.281     1342     992.3       50    SwPowerCap   |======================          |
    2287.977     1342     991.5       50    SwPowerCap   |======================          |
    2338.862     1342     991.5       50    SwPowerCap   |======================          |
    2389.595     1342     991.4       50    SwPowerCap   |======================          |
    2440.390     1342     991.4       50    SwPowerCap   |======================          |
    2491.182     1342     990.8       50    SwPowerCap   |======================          |
    2542.068     1342     990.8       50    SwPowerCap   |======================          |
    2592.883     1342     989.4       50    SwPowerCap   |======================          |
    2643.035     1342     989.4       50    SwPowerCap   |======================          |
    2693.780     1327     988.2       50    SwPowerCap   |======================          |
    2744.537     1327     988.2       50    SwPowerCap   |======================          |
    2795.307     1342     987.6       50    SwPowerCap   |======================          |
    2845.988     1342     987.6       50    SwPowerCap   |======================          |
    2896.785     1342     987.1       50    SwPowerCap   |======================          |
    2947.534     1342     987.1       50    SwPowerCap   |======================          |
    3000.411     1342     986.9       50    SwPowerCap   |======================          |
    3050.697     1342     987.4       50    SwPowerCap   |======================          |
    3101.456     1342     987.4       50    SwPowerCap   |======================          |
    3152.307     1357     989.3       51    SwPowerCap   |======================          |
    3204.182     1357     989.3       51    SwPowerCap   |======================          |
    3254.879     1342     989.1       50    SwPowerCap   |======================          |
    3305.686     1342     989.1       50    SwPowerCap   |======================          |
    3356.393     1342     988.5       51    SwPowerCap   |======================          |
    3407.185     1342     988.5       51    SwPowerCap   |======================          |
    3457.922     1342     988.5       51    SwPowerCap   |======================          |
    3508.880     1342     988.5       51    SwPowerCap   |======================          |
    3559.672     1342     988.6       51    SwPowerCap   |======================          |
    3610.461     1342     988.6       51    SwPowerCap   |======================          |
    3661.266     1342     988.6       51    SwPowerCap   |======================          |
    3712.036     1342     988.6       51    SwPowerCap   |======================          |
    3762.794     1342     988.5       51    SwPowerCap   |======================          |
    3813.541     1342     988.5       51    SwPowerCap   |======================          |
Average Runtime: 383.274 us
Average Throughput: 1434.37 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3921.028 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3860 J (avg 984.6 W over window)
SM Clock: avg 1407.2 MHz sd 94.5 MHz min 1342 MHz max 1965 MHz
Power: avg 884.9 W min 248.304 W max 1004.49 W
Temp: avg 52.0 C min 36 C max 55 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.405     1965     248.3       36          none   |================================|
      56.796     1965     248.3       36          none   |================================|
     106.945     1507     291.4       36          none   |=========================       |
     157.444     1432     291.4       36          none   |=======================         |
     208.232     1432     371.3       45    SwPowerCap   |=======================         |
     258.942     1417     371.3       45    SwPowerCap   |=======================         |
     310.000     1417     449.4       47    SwPowerCap   |=======================         |
     360.709     1440     524.5       49    SwPowerCap   |=======================         |
     410.799     1440     524.5       49    SwPowerCap   |=======================         |
     461.701     1432     603.4       50    SwPowerCap   |=======================         |
     512.237     1432     603.4       50    SwPowerCap   |=======================         |
     563.160     1342     676.4       50    SwPowerCap   |======================          |
     613.757     1342     676.4       50    SwPowerCap   |======================          |
     664.383     1410     746.2       50    SwPowerCap   |=======================         |
     715.101     1410     746.2       50    SwPowerCap   |=======================         |
     765.881     1395     821.2       51    SwPowerCap   |=======================         |
     816.429     1395     821.2       51    SwPowerCap   |=======================         |
     866.768     1395     895.5       52    SwPowerCap   |=======================         |
     917.163     1395     895.5       52    SwPowerCap   |=======================         |
     967.517     1395     971.9       52    SwPowerCap   |=======================         |
    1017.984     1395     971.9       52    SwPowerCap   |=======================         |
    1068.542     1380    1004.5       53    SwPowerCap   |======================          |
    1119.224     1380    1004.5       53    SwPowerCap   |======================          |
    1169.948     1365    1000.8       53    SwPowerCap   |======================          |
    1220.466     1365    1000.8       53    SwPowerCap   |======================          |
    1271.000     1365     999.1       53    SwPowerCap   |======================          |
    1321.987     1365     999.1       53    SwPowerCap   |======================          |
    1372.474     1410     992.0       53    SwPowerCap   |=======================         |
    1422.792     1410     992.0       53    SwPowerCap   |=======================         |
    1473.459     1387     988.0       53    SwPowerCap   |=======================         |
    1523.991     1387     988.0       53    SwPowerCap   |=======================         |
    1574.632     1380     989.2       53    SwPowerCap   |======================          |
    1625.139     1380     989.2       53    SwPowerCap   |======================          |
    1675.721     1395     991.4       53    SwPowerCap   |=======================         |
    1726.219     1395     991.4       53    SwPowerCap   |=======================         |
    1777.107     1417     991.2       54    SwPowerCap   |=======================         |
    1827.680     1417     991.2       54    SwPowerCap   |=======================         |
    1878.689     1402     991.3       54    SwPowerCap   |=======================         |
    1929.619     1402     991.3       54    SwPowerCap   |=======================         |
    1980.120     1365     991.5       54    SwPowerCap   |======================          |
    2030.486     1365     991.5       54    SwPowerCap   |======================          |
    2081.124     1387     988.9       54    SwPowerCap   |=======================         |
    2131.947     1387     988.9       54    SwPowerCap   |=======================         |
    2182.843     1372     985.8       54    SwPowerCap   |======================          |
    2233.375     1372     985.8       54    SwPowerCap   |======================          |
    2284.169     1410     984.5       54    SwPowerCap   |=======================         |
    2342.140     1410     984.5       54    SwPowerCap   |=======================         |
    2392.466     1395     988.4       54    SwPowerCap   |=======================         |
    2442.893     1395     988.4       54    SwPowerCap   |=======================         |
    2493.633     1365     987.3       54    SwPowerCap   |======================          |
    2544.111     1365     987.3       54    SwPowerCap   |======================          |
    2595.148     1380     985.9       54    SwPowerCap   |======================          |
    2645.723     1380     985.9       54    SwPowerCap   |======================          |
    2696.213     1380     987.8       54    SwPowerCap   |======================          |
    2746.696     1380     987.8       54    SwPowerCap   |======================          |
    2797.489     1395     984.8       54    SwPowerCap   |=======================         |
    2847.716     1395     984.8       54    SwPowerCap   |=======================         |
    2898.569     1410     987.3       54    SwPowerCap   |=======================         |
    2948.892     1410     987.3       54    SwPowerCap   |=======================         |
    2999.450     1365     983.8       54    SwPowerCap   |======================          |
    3049.770     1365     983.8       54    SwPowerCap   |======================          |
    3100.161     1350     982.5       54    SwPowerCap   |======================          |
    3151.143     1350     982.5       54    SwPowerCap   |======================          |
    3201.888     1395     984.1       54    SwPowerCap   |=======================         |
    3252.305     1395     984.1       54    SwPowerCap   |=======================         |
    3302.902     1380     987.4       55    SwPowerCap   |======================          |
    3353.705     1380     987.4       55    SwPowerCap   |======================          |
    3404.601     1395     985.8       54    SwPowerCap   |=======================         |
    3455.186     1395     985.8       54    SwPowerCap   |=======================         |
    3505.698     1387     985.9       54    SwPowerCap   |=======================         |
    3556.196     1387     985.9       54    SwPowerCap   |=======================         |
    3606.974     1380     988.4       55    SwPowerCap   |======================          |
    3657.563     1380     988.4       55    SwPowerCap   |======================          |
    3708.316     1402     987.7       54    SwPowerCap   |=======================         |
    3758.786     1402     987.7       54    SwPowerCap   |=======================         |
    3809.392     1380     989.7       55    SwPowerCap   |======================          |
    3859.912     1395     989.7       55    SwPowerCap   |=======================         |
Average Runtime: 390.3 us
Average Throughput: 1408.55 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3865.601 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3845 J (avg 994.9 W over window)
SM Clock: avg 1333.8 MHz sd 130.7 MHz min 1260 MHz max 1965 MHz
Power: avg 881.3 W min 249.158 W max 1012.04 W
Temp: avg 52.3 C min 38 C max 54 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.190     1965     249.2       38          none   |================================|
      51.850     1965     255.1       38          none   |================================|
     102.593     1965     255.1       38          none   |================================|
     153.395     1365     344.4       47    SwPowerCap   |======================          |
     204.164     1365     344.4       47    SwPowerCap   |======================          |
     254.970     1305     410.9       48    SwPowerCap   |=====================           |
     305.763     1305     410.9       48    SwPowerCap   |=====================           |
     356.483     1425     501.0       50    SwPowerCap   |=======================         |
     407.463     1425     501.0       50    SwPowerCap   |=======================         |
     458.228     1387     581.7       51    SwPowerCap   |=======================         |
     509.117     1387     581.7       51    SwPowerCap   |=======================         |
     559.958     1305     655.1       51    SwPowerCap   |=====================           |
     610.839     1305     655.1       51    SwPowerCap   |=====================           |
     661.671     1260     724.6       51    SwPowerCap   |=====================           |
     712.506     1297     724.6       51    SwPowerCap   |=====================           |
     763.364     1297     795.3       51    SwPowerCap   |=====================           |
     814.255     1312     795.3       51    SwPowerCap   |=====================           |
     865.109     1312     868.7       52    SwPowerCap   |=====================           |
     915.960     1297     929.3       52    SwPowerCap   |=====================           |
     966.821     1297     929.3       52    SwPowerCap   |=====================           |
    1017.657     1297    1012.0       53    SwPowerCap   |=====================           |
    1068.537     1297    1012.0       53    SwPowerCap   |=====================           |
    1119.266     1305     999.2       53    SwPowerCap   |=====================           |
    1170.099     1305     999.2       53    SwPowerCap   |=====================           |
    1220.826     1290     996.1       53    SwPowerCap   |=====================           |
    1271.713     1290     996.1       53    SwPowerCap   |=====================           |
    1322.396     1297     989.9       53    SwPowerCap   |=====================           |
    1373.384     1297     989.9       53    SwPowerCap   |=====================           |
    1424.110     1297     984.4       53    SwPowerCap   |=====================           |
    1475.022     1297     984.4       53    SwPowerCap   |=====================           |
    1525.767     1297     981.7       53    SwPowerCap   |=====================           |
    1576.759     1297     981.7       53    SwPowerCap   |=====================           |
    1627.462     1297     984.7       53    SwPowerCap   |=====================           |
    1678.414     1297     984.7       53    SwPowerCap   |=====================           |
    1729.145     1305     989.0       53    SwPowerCap   |=====================           |
    1780.137     1305     989.0       53    SwPowerCap   |=====================           |
    1830.844     1275     989.1       53    SwPowerCap   |=====================           |
    1881.769     1275     989.1       53    SwPowerCap   |=====================           |
    1932.474     1305     987.9       53    SwPowerCap   |=====================           |
    1983.404     1305     987.9       53    SwPowerCap   |=====================           |
    2034.128     1297     987.1       54    SwPowerCap   |=====================           |
    2084.996     1297     987.1       54    SwPowerCap   |=====================           |
    2135.699     1297     986.2       54    SwPowerCap   |=====================           |
    2186.645     1297     986.2       54    SwPowerCap   |=====================           |
    2237.343     1297     986.3       54    SwPowerCap   |=====================           |
    2288.361     1297     986.3       54    SwPowerCap   |=====================           |
    2339.093     1297     986.9       54    SwPowerCap   |=====================           |
    2390.082     1297     986.9       54    SwPowerCap   |=====================           |
    2440.764     1305     989.3       54    SwPowerCap   |=====================           |
    2491.777     1305     989.3       54    SwPowerCap   |=====================           |
    2542.520     1305     990.2       54    SwPowerCap   |=====================           |
    2593.533     1305     990.2       54    SwPowerCap   |=====================           |
    2644.245     1305     990.9       54    SwPowerCap   |=====================           |
    2695.313     1305     990.9       54    SwPowerCap   |=====================           |
    2746.017     1305     991.4       54    SwPowerCap   |=====================           |
    2797.053     1305     991.4       54    SwPowerCap   |=====================           |
    2847.757     1305     991.5       54    SwPowerCap   |=====================           |
    2898.764     1305     991.5       54    SwPowerCap   |=====================           |
    2949.480     1305     992.3       54    SwPowerCap   |=====================           |
    3000.355     1305     992.3       54    SwPowerCap   |=====================           |
    3051.085     1305     991.9       54    SwPowerCap   |=====================           |
    3102.042     1305     991.9       54    SwPowerCap   |=====================           |
    3152.739     1305     991.6       54    SwPowerCap   |=====================           |
    3203.733     1305     991.6       54    SwPowerCap   |=====================           |
    3254.395     1305     991.8       54    SwPowerCap   |=====================           |
    3305.388     1305     991.8       54    SwPowerCap   |=====================           |
    3356.107     1305     991.8       54    SwPowerCap   |=====================           |
    3407.173     1305     991.8       54    SwPowerCap   |=====================           |
    3457.902     1305     990.7       54    SwPowerCap   |=====================           |
    3508.846     1305     990.7       54    SwPowerCap   |=====================           |
    3559.558     1305     990.1       54    SwPowerCap   |=====================           |
    3610.574     1305     990.1       54    SwPowerCap   |=====================           |
    3662.281     1297     988.9       54    SwPowerCap   |=====================           |
    3713.178     1297     988.9       54    SwPowerCap   |=====================           |
    3763.863     1305     988.6       54    SwPowerCap   |=====================           |
    3814.833     1305     988.6       54    SwPowerCap   |=====================           |
Average Runtime: 383.682 us
Average Throughput: 1432.84 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 24, stages 35, cluster shape 9, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3960.709 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3853 J (avg 972.8 W over window)
SM Clock: avg 1350.3 MHz sd 106.4 MHz min 1237 MHz max 1965 MHz
Power: avg 889.5 W min 252.111 W max 1004.78 W
Temp: avg 49.0 C min 34 C max 51 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.215     1965     252.1       34          none   |================================|
      51.490     1965     252.1       34          none   |================================|
     102.186     1455     299.0       43          none   |========================        |
     153.245     1350     299.0       43          none   |======================          |
     203.934     1350     377.5       44    SwPowerCap   |======================          |
     254.914     1395     377.5       44    SwPowerCap   |=======================         |
     305.610     1395     457.2       44    SwPowerCap   |=======================         |
     356.659     1372     534.4       47    SwPowerCap   |======================          |
     407.383     1372     534.4       47    SwPowerCap   |======================          |
     458.320     1372     612.7       47    SwPowerCap   |======================          |
     509.036     1372     612.7       47    SwPowerCap   |======================          |
     559.111     1372     684.3       47    SwPowerCap   |======================          |
     609.746     1372     684.3       47    SwPowerCap   |======================          |
     660.568     1305     754.4       47    SwPowerCap   |=====================           |
     711.218     1305     754.4       47    SwPowerCap   |=====================           |
     762.029     1327     829.4       48    SwPowerCap   |======================          |
     812.701     1327     829.4       48    SwPowerCap   |======================          |
     863.512     1365     902.7       49    SwPowerCap   |======================          |
     914.148     1365     902.7       49    SwPowerCap   |======================          |
     965.026     1305     975.8       48    SwPowerCap   |=====================           |
    1015.681     1305     975.8       48    SwPowerCap   |=====================           |
    1066.628     1342    1004.8       49    SwPowerCap   |======================          |
    1117.277     1342    1004.8       49    SwPowerCap   |======================          |
    1168.244     1290    1000.2       49    SwPowerCap   |=====================           |
    1218.893     1290    1000.2       49    SwPowerCap   |=====================           |
    1269.812     1237     997.8       49    SwPowerCap   |====================            |
    1320.467     1237     997.8       49    SwPowerCap   |====================            |
    1371.442     1357     993.3       50    SwPowerCap   |======================          |
    1422.106     1357     993.3       50    SwPowerCap   |======================          |
    1473.056     1290     990.4       49    SwPowerCap   |=====================           |
    1523.732     1290     990.4       49    SwPowerCap   |=====================           |
    1574.739     1305     989.7       50    SwPowerCap   |=====================           |
    1625.405     1305     989.7       50    SwPowerCap   |=====================           |
    1676.177     1357     992.0       50    SwPowerCap   |======================          |
    1726.869     1357     992.0       50    SwPowerCap   |======================          |
    1777.618     1305     992.7       50    SwPowerCap   |=====================           |
    1828.392     1305     992.7       50    SwPowerCap   |=====================           |
    1879.084     1350     993.7       50    SwPowerCap   |======================          |
    1929.868     1350     993.7       50    SwPowerCap   |======================          |
    1980.588     1335     992.9       50    SwPowerCap   |======================          |
    2031.408     1335     992.9       50    SwPowerCap   |======================          |
    2082.178     1335     989.7       50    SwPowerCap   |======================          |
    2132.961     1335     989.7       50    SwPowerCap   |======================          |
    2183.804     1305     990.8       50    SwPowerCap   |=====================           |
    2234.646     1305     990.8       50    SwPowerCap   |=====================           |
    2285.422     1335     988.1       50    SwPowerCap   |======================          |
    2336.252     1335     988.1       50    SwPowerCap   |======================          |
    2387.022     1305     988.5       50    SwPowerCap   |=====================           |
    2437.823     1305     988.5       50    SwPowerCap   |=====================           |
    2488.634     1357     990.1       51    SwPowerCap   |======================          |
    2539.355     1357     990.1       51    SwPowerCap   |======================          |
    2590.332     1372     987.9       51    SwPowerCap   |======================          |
    2640.998     1372     987.9       51    SwPowerCap   |======================          |
    2691.742     1342     987.5       51    SwPowerCap   |======================          |
    2742.519     1342     987.5       51    SwPowerCap   |======================          |
    2793.288     1365     986.9       51    SwPowerCap   |======================          |
    2843.999     1365     986.9       51    SwPowerCap   |======================          |
    2894.649     1305     987.3       51    SwPowerCap   |=====================           |
    2945.420     1305     987.3       51    SwPowerCap   |=====================           |
    2996.155     1357     986.2       51    SwPowerCap   |======================          |
    3046.892     1357     986.2       51    SwPowerCap   |======================          |
    3097.685     1365     989.5       51    SwPowerCap   |======================          |
    3148.467     1365     989.5       51    SwPowerCap   |======================          |
    3199.254     1305     990.8       51    SwPowerCap   |=====================           |
    3250.020     1305     990.8       51    SwPowerCap   |=====================           |
    3300.809     1350     990.1       51    SwPowerCap   |======================          |
    3351.629     1350     990.1       51    SwPowerCap   |======================          |
    3402.391     1320     990.5       51    SwPowerCap   |=====================           |
    3453.161     1320     990.5       51    SwPowerCap   |=====================           |
    3503.927     1350     988.1       51    SwPowerCap   |======================          |
    3554.677     1350     988.1       51    SwPowerCap   |======================          |
    3605.503     1357     988.5       51    SwPowerCap   |======================          |
    3656.178     1237     988.5       51    SwPowerCap   |====================            |
    3706.951     1237     989.7       51    SwPowerCap   |====================            |
    3757.689     1305     989.7       51    SwPowerCap   |=====================           |
    3808.387     1305     990.5       51    SwPowerCap   |=====================           |
    3859.165     1350     986.3       51    SwPowerCap   |======================          |
    3909.824     1350     986.3       51    SwPowerCap   |======================          |
Average Runtime: 394.134 us
Average Throughput: 1394.84 TFLOP/s
```

</details>

### 8192x4096x16384

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 4096 * 16384
Die SMs: 76 / 72, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 76: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 72: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4071.806 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3934 J (avg 966.3 W over window)
SM Clock: avg 1483.1 MHz sd 115.0 MHz min 1282 MHz max 1965 MHz
Power: avg 872.9 W min 247.607 W max 992.758 W
Temp: avg 50.0 C min 36 C max 53 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.185     1965     247.8       36          none   |================================|
      51.829     1965     247.6       36          none   |================================|
     102.724     1500     247.6       36          none   |========================        |
     153.641     1500     336.4       45          none   |========================        |
     204.557     1477     336.4       45          none   |========================        |
     255.432     1477     401.7       47    SwPowerCap   |========================        |
     306.369     1492     490.7       47    SwPowerCap   |========================        |
     357.320     1492     490.7       47    SwPowerCap   |========================        |
     408.162     1470     562.2       48    SwPowerCap   |========================        |
     459.087     1470     562.2       48    SwPowerCap   |========================        |
     509.909     1282     630.2       48    SwPowerCap   |=====================           |
     560.752     1282     630.2       48    SwPowerCap   |=====================           |
     611.651     1537     700.7       48    SwPowerCap   |=========================       |
     662.575     1537     700.7       48    SwPowerCap   |=========================       |
     713.447     1575     777.7       51    SwPowerCap   |==========================      |
     764.320     1575     777.7       51    SwPowerCap   |==========================      |
     815.241     1515     841.9       50    SwPowerCap   |=========================       |
     866.151     1515     841.9       50    SwPowerCap   |=========================       |
     917.118     1372     923.8       51    SwPowerCap   |======================          |
     968.037     1372     923.8       51    SwPowerCap   |======================          |
    1018.961     1522     992.8       49    SwPowerCap   |=========================       |
    1069.872     1522     992.8       49    SwPowerCap   |=========================       |
    1120.799     1297     979.5       51    SwPowerCap   |=====================           |
    1171.763     1297     979.5       51    SwPowerCap   |=====================           |
    1222.685     1500     964.5       50    SwPowerCap   |========================        |
    1273.609     1500     964.5       50    SwPowerCap   |========================        |
    1324.592     1432     965.1       51    SwPowerCap   |=======================         |
    1375.491     1432     965.1       51    SwPowerCap   |=======================         |
    1426.314     1342     958.3       50    SwPowerCap   |======================          |
    1477.230     1342     958.3       50    SwPowerCap   |======================          |
    1527.991     1492     969.0       50    SwPowerCap   |========================        |
    1578.814     1492     969.0       50    SwPowerCap   |========================        |
    1629.740     1530     970.0       50    SwPowerCap   |=========================       |
    1680.588     1530     970.0       50    SwPowerCap   |=========================       |
    1731.508     1365     965.5       50    SwPowerCap   |======================          |
    1782.311     1365     965.5       50    SwPowerCap   |======================          |
    1833.277     1560     958.6       50    SwPowerCap   |=========================       |
    1884.196     1560     958.6       50    SwPowerCap   |=========================       |
    1935.112     1402     958.5       51    SwPowerCap   |=======================         |
    1986.051     1402     958.5       51    SwPowerCap   |=======================         |
    2036.948     1552     963.5       50    SwPowerCap   |=========================       |
    2087.859     1552     963.5       50    SwPowerCap   |=========================       |
    2138.858     1552     959.0       52    SwPowerCap   |=========================       |
    2189.834     1552     959.0       52    SwPowerCap   |=========================       |
    2240.693     1500     963.5       52    SwPowerCap   |========================        |
    2291.627     1500     963.5       52    SwPowerCap   |========================        |
    2342.591     1605     971.9       52    SwPowerCap   |==========================      |
    2393.484     1605     971.9       52    SwPowerCap   |==========================      |
    2444.314     1312     969.5       52    SwPowerCap   |=====================           |
    2495.224     1312     969.5       52    SwPowerCap   |=====================           |
    2546.014     1485     965.1       51    SwPowerCap   |========================        |
    2596.858     1485     965.1       51    SwPowerCap   |========================        |
    2647.693     1432     973.2       53    SwPowerCap   |=======================         |
    2698.523     1432     973.2       53    SwPowerCap   |=======================         |
    2749.463     1455     974.6       51    SwPowerCap   |========================        |
    2800.286     1455     974.6       51    SwPowerCap   |========================        |
    2851.163     1560     982.2       51    SwPowerCap   |=========================       |
    2902.021     1560     982.2       51    SwPowerCap   |=========================       |
    2952.874     1552     978.5       52    SwPowerCap   |=========================       |
    3003.744     1552     978.5       52    SwPowerCap   |=========================       |
    3054.603     1305     976.9       53    SwPowerCap   |=====================           |
    3105.426     1567     976.9       53    SwPowerCap   |==========================      |
    3156.310     1567     977.9       50    SwPowerCap   |==========================      |
    3207.160     1470     977.9       50    SwPowerCap   |========================        |
    3257.908     1470     980.7       52    SwPowerCap   |========================        |
    3308.764     1432     967.5       51    SwPowerCap   |=======================         |
    3359.489     1432     967.5       51    SwPowerCap   |=======================         |
    3410.312     1575     968.4       51    SwPowerCap   |==========================      |
    3461.052     1575     968.4       51    SwPowerCap   |==========================      |
    3511.835     1402     977.6       52    SwPowerCap   |=======================         |
    3562.581     1402     977.6       52    SwPowerCap   |=======================         |
    3613.431     1537     968.7       52    SwPowerCap   |=========================       |
    3664.373     1537     968.7       52    SwPowerCap   |=========================       |
    3715.264     1342     965.2       52    SwPowerCap   |======================          |
    3766.126     1342     965.2       52    SwPowerCap   |======================          |
    3817.107     1552     958.1       51    SwPowerCap   |=========================       |
    3868.009     1552     958.1       51    SwPowerCap   |=========================       |
    3918.918     1402     964.7       52    SwPowerCap   |=======================         |
    3969.880     1402     964.7       52    SwPowerCap   |=======================         |
    4020.795     1522     966.0       51    SwPowerCap   |=========================       |
Average Runtime: 815.608 us
Average Throughput: 1348.09 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 70: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 78: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4066.557 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3972 J (avg 976.9 W over window)
SM Clock: avg 1488.1 MHz sd 120.6 MHz min 1342 MHz max 1965 MHz
Power: avg 877.7 W min 244.373 W max 994.385 W
Temp: avg 50.2 C min 37 C max 52 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.113     1965     244.4       37          none   |================================|
      51.032     1965     244.4       37          none   |================================|
     101.830     1965     316.5       47          none   |================================|
     152.638     1965     316.5       47          none   |================================|
     203.438     1530     393.0       47    SwPowerCap   |=========================       |
     254.259     1530     393.0       47    SwPowerCap   |=========================       |
     305.069     1530     472.9       49    SwPowerCap   |=========================       |
     355.885     1530     472.9       49    SwPowerCap   |=========================       |
     406.700     1485     552.1       50    SwPowerCap   |========================        |
     457.516     1485     552.1       50    SwPowerCap   |========================        |
     508.331     1425     617.2       49    SwPowerCap   |=======================         |
     559.100     1425     617.2       49    SwPowerCap   |=======================         |
     609.916     1500     693.9       49    SwPowerCap   |========================        |
     660.670     1500     693.9       49    SwPowerCap   |========================        |
     711.428     1462     765.7       50    SwPowerCap   |========================        |
     762.251     1462     765.7       50    SwPowerCap   |========================        |
     812.973     1372     838.7       50    SwPowerCap   |======================          |
     863.840     1372     838.7       50    SwPowerCap   |======================          |
     914.630     1560     913.1       51    SwPowerCap   |=========================       |
     965.466     1560     913.1       51    SwPowerCap   |=========================       |
    1016.306     1537     983.5       50    SwPowerCap   |=========================       |
    1067.231     1537     983.5       50    SwPowerCap   |=========================       |
    1118.075     1537     994.4       51    SwPowerCap   |=========================       |
    1168.921     1537     994.4       51    SwPowerCap   |=========================       |
    1219.780     1462     985.3       51    SwPowerCap   |========================        |
    1270.624     1462     985.3       51    SwPowerCap   |========================        |
    1321.477     1477     982.5       51    SwPowerCap   |========================        |
    1372.301     1477     982.5       51    SwPowerCap   |========================        |
    1423.163     1455     977.3       51    SwPowerCap   |========================        |
    1474.012     1455     977.3       51    SwPowerCap   |========================        |
    1524.860     1485     973.1       51    SwPowerCap   |========================        |
    1575.709     1485     973.1       51    SwPowerCap   |========================        |
    1626.559     1500     976.3       50    SwPowerCap   |========================        |
    1677.352     1500     976.3       50    SwPowerCap   |========================        |
    1728.148     1372     975.0       50    SwPowerCap   |======================          |
    1778.963     1372     975.0       50    SwPowerCap   |======================          |
    1829.712     1425     976.2       51    SwPowerCap   |=======================         |
    1880.497     1425     976.2       51    SwPowerCap   |=======================         |
    1931.280     1342     972.8       50    SwPowerCap   |======================          |
    1982.087     1342     972.8       50    SwPowerCap   |======================          |
    2032.948     1485     970.6       51    SwPowerCap   |========================        |
    2083.799     1402     970.6       51    SwPowerCap   |=======================         |
    2134.675     1402     966.3       50    SwPowerCap   |=======================         |
    2185.512     1522     967.7       50    SwPowerCap   |=========================       |
    2236.347     1522     967.7       51    SwPowerCap   |=========================       |
    2287.205     1425     969.7       52    SwPowerCap   |=======================         |
    2338.041     1425     969.7       52    SwPowerCap   |=======================         |
    2388.883     1470     965.7       51    SwPowerCap   |========================        |
    2439.741     1470     965.7       51    SwPowerCap   |========================        |
    2490.581     1440     966.3       51    SwPowerCap   |=======================         |
    2541.428     1440     966.3       51    SwPowerCap   |=======================         |
    2592.284     1507     973.6       52    SwPowerCap   |=========================       |
    2643.133     1507     973.6       52    SwPowerCap   |=========================       |
    2693.929     1425     975.8       51    SwPowerCap   |=======================         |
    2744.720     1425     975.8       51    SwPowerCap   |=======================         |
    2795.583     1470     972.0       51    SwPowerCap   |========================        |
    2846.307     1470     972.0       51    SwPowerCap   |========================        |
    2897.080     1537     974.5       51    SwPowerCap   |=========================       |
    2947.892     1537     974.5       51    SwPowerCap   |=========================       |
    2998.658     1485     980.8       51    SwPowerCap   |========================        |
    3049.511     1485     980.8       51    SwPowerCap   |========================        |
    3100.254     1477     980.4       52    SwPowerCap   |========================        |
    3151.191     1477     980.4       52    SwPowerCap   |========================        |
    3201.903     1500     979.2       51    SwPowerCap   |========================        |
    3252.864     1500     979.2       51    SwPowerCap   |========================        |
    3303.578     1387     978.4       52    SwPowerCap   |=======================         |
    3354.563     1387     978.4       52    SwPowerCap   |=======================         |
    3405.280     1425     978.1       51    SwPowerCap   |=======================         |
    3456.260     1425     978.1       51    SwPowerCap   |=======================         |
    3506.985     1425     981.1       51    SwPowerCap   |=======================         |
    3557.960     1425     981.1       51    SwPowerCap   |=======================         |
    3608.674     1432     980.1       51    SwPowerCap   |=======================         |
    3659.605     1432     980.1       51    SwPowerCap   |=======================         |
    3710.317     1440     975.3       51    SwPowerCap   |=======================         |
    3761.109     1440     975.3       51    SwPowerCap   |=======================         |
    3811.820     1425     982.6       52    SwPowerCap   |=======================         |
    3862.556     1425     982.6       52    SwPowerCap   |=======================         |
    3913.245     1500     978.6       51    SwPowerCap   |========================        |
    3964.120     1500     978.6       51    SwPowerCap   |========================        |
    4014.812     1402     984.4       52    SwPowerCap   |=======================         |
Average Runtime: 806.706 us
Average Throughput: 1362.96 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 74 / 74, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4067.738 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3947 J (avg 970.5 W over window)
SM Clock: avg 1467.5 MHz sd 114.2 MHz min 1327 MHz max 1965 MHz
Power: avg 883.3 W min 257.239 W max 992.834 W
Temp: avg 58.9 C min 45 C max 62 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.296     1965     257.2       45          none   |================================|
      51.928     1965     293.6       45          none   |================================|
     102.843     1965     293.6       45          none   |================================|
     153.560     1477     371.7       54    SwPowerCap   |========================        |
     204.563     1477     371.7       54    SwPowerCap   |========================        |
     255.295     1447     448.4       55    SwPowerCap   |========================        |
     306.339     1447     448.4       55    SwPowerCap   |========================        |
     357.025     1485     524.4       57    SwPowerCap   |========================        |
     407.994     1485     524.4       57    SwPowerCap   |========================        |
     458.697     1440     589.5       58    SwPowerCap   |=======================         |
     509.713     1440     589.5       58    SwPowerCap   |=======================         |
     560.398     1455     668.8       59    SwPowerCap   |========================        |
     611.394     1455     668.8       59    SwPowerCap   |========================        |
     662.260     1432     740.1       58    SwPowerCap   |=======================         |
     713.220     1432     740.1       58    SwPowerCap   |=======================         |
     763.909     1402     810.0       58    SwPowerCap   |=======================         |
     814.755     1402     810.0       58    SwPowerCap   |=======================         |
     865.468     1417     880.0       58    SwPowerCap   |=======================         |
     916.228     1417     880.0       58    SwPowerCap   |=======================         |
     966.918     1507     961.1       59    SwPowerCap   |=========================       |
    1017.787     1507     961.1       59    SwPowerCap   |=========================       |
    1068.587     1462     992.6       59    SwPowerCap   |========================        |
    1119.448     1462     992.6       59    SwPowerCap   |========================        |
    1170.278     1462     986.2       59    SwPowerCap   |========================        |
    1221.134     1462     986.2       59    SwPowerCap   |========================        |
    1271.964     1530     990.5       60    SwPowerCap   |=========================       |
    1322.838     1530     990.5       60    SwPowerCap   |=========================       |
    1373.678     1462     984.4       60    SwPowerCap   |========================        |
    1424.535     1462     984.4       60    SwPowerCap   |========================        |
    1475.387     1485     990.9       59    SwPowerCap   |========================        |
    1526.261     1485     990.9       59    SwPowerCap   |========================        |
    1577.097     1350     985.1       59    SwPowerCap   |======================          |
    1627.901     1350     985.1       59    SwPowerCap   |======================          |
    1678.796     1507     985.5       59    SwPowerCap   |=========================       |
    1729.573     1507     985.5       59    SwPowerCap   |=========================       |
    1780.428     1462     988.9       60    SwPowerCap   |========================        |
    1831.168     1462     988.9       60    SwPowerCap   |========================        |
    1881.972     1447     984.1       59    SwPowerCap   |========================        |
    1932.778     1447     984.1       59    SwPowerCap   |========================        |
    1983.526     1545     984.6       60    SwPowerCap   |=========================       |
    2034.389     1545     984.6       60    SwPowerCap   |=========================       |
    2085.169     1432     985.6       60    SwPowerCap   |=======================         |
    2136.047     1432     985.6       60    SwPowerCap   |=======================         |
    2186.836     1387     992.8       62    SwPowerCap   |=======================         |
    2237.712     1387     992.8       62    SwPowerCap   |=======================         |
    2288.536     1380     984.6       59    SwPowerCap   |======================          |
    2339.404     1380     984.6       59    SwPowerCap   |======================          |
    2390.241     1380     973.8       60    SwPowerCap   |======================          |
    2441.110     1380     973.8       60    SwPowerCap   |======================          |
    2491.906     1477     973.7       60    SwPowerCap   |========================        |
    2542.767     1477     973.7       60    SwPowerCap   |========================        |
    2593.623     1545     973.2       61    SwPowerCap   |=========================       |
    2644.523     1545     973.2       61    SwPowerCap   |=========================       |
    2695.524     1402     969.2       60    SwPowerCap   |=======================         |
    2746.320     1402     969.2       60    SwPowerCap   |=======================         |
    2797.155     1485     963.5       60    SwPowerCap   |========================        |
    2847.921     1432     963.5       60    SwPowerCap   |=======================         |
    2898.701     1432     973.2       61    SwPowerCap   |=======================         |
    2949.484     1380     973.2       61    SwPowerCap   |======================          |
    3000.184     1380     965.8       60    SwPowerCap   |======================          |
    3051.045     1530     975.1       60    SwPowerCap   |=========================       |
    3101.836     1530     975.1       61    SwPowerCap   |=========================       |
    3152.718     1462     968.4       61    SwPowerCap   |========================        |
    3203.544     1462     968.4       61    SwPowerCap   |========================        |
    3254.424     1485     967.8       60    SwPowerCap   |========================        |
    3305.214     1485     967.8       60    SwPowerCap   |========================        |
    3356.046     1395     974.6       60    SwPowerCap   |=======================         |
    3406.842     1395     974.6       60    SwPowerCap   |=======================         |
    3457.687     1327     977.5       61    SwPowerCap   |======================          |
    3508.562     1327     977.5       61    SwPowerCap   |======================          |
    3559.398     1387     970.2       60    SwPowerCap   |=======================         |
    3610.248     1387     970.2       60    SwPowerCap   |=======================         |
    3661.280     1417     981.1       60    SwPowerCap   |=======================         |
    3712.137     1417     981.1       60    SwPowerCap   |=======================         |
    3762.927     1545     986.1       60    SwPowerCap   |=========================       |
    3813.771     1545     986.1       60    SwPowerCap   |=========================       |
    3864.500     1545     987.4       62    SwPowerCap   |=========================       |
    3915.297     1545     987.4       62    SwPowerCap   |=========================       |
    3966.131     1327     983.3       60    SwPowerCap   |======================          |
    4016.902     1327     983.3       60    SwPowerCap   |======================          |
Average Runtime: 816.03 us
Average Throughput: 1347.39 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 74 / 74, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4024.402 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3873 J (avg 962.5 W over window)
SM Clock: avg 1506.1 MHz sd 118.3 MHz min 1357 MHz max 1965 MHz
Power: avg 870.0 W min 239.08 W max 982.802 W
Temp: avg 43.9 C min 30 C max 46 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.235     1965     239.1       30          none   |================================|
      51.252     1965     239.1       30          none   |================================|
     102.166     1965     291.2       40    SwPowerCap   |================================|
     153.130     1965     291.2       40    SwPowerCap   |================================|
     204.036     1440     358.6       40    SwPowerCap   |=======================         |
     254.912     1470     358.6       40    SwPowerCap   |========================        |
     305.807     1470     422.5       40    SwPowerCap   |========================        |
     356.706     1515     422.5       40    SwPowerCap   |=========================       |
     407.566     1515     514.4       43    SwPowerCap   |=========================       |
     458.506     1462     583.7       43    SwPowerCap   |========================        |
     509.456     1462     583.7       43    SwPowerCap   |========================        |
     563.279     1357     660.8       43    SwPowerCap   |======================          |
     614.350     1357     660.8       43    SwPowerCap   |======================          |
     667.231     1470     736.2       43    SwPowerCap   |========================        |
     718.213     1470     736.2       43    SwPowerCap   |========================        |
     768.900     1657     804.3       45    SwPowerCap   |===========================     |
     819.754     1657     804.3       45    SwPowerCap   |===========================     |
     870.454     1530     868.3       45    SwPowerCap   |=========================       |
     921.242     1530     868.3       45    SwPowerCap   |=========================       |
     972.065     1477     956.3       44    SwPowerCap   |========================        |
    1022.753     1477     956.3       44    SwPowerCap   |========================        |
    1073.629     1552     975.5       44    SwPowerCap   |=========================       |
    1124.373     1552     975.5       44    SwPowerCap   |=========================       |
    1175.289     1380     976.9       43    SwPowerCap   |======================          |
    1226.147     1380     976.9       43    SwPowerCap   |======================          |
    1277.050     1522     975.6       45    SwPowerCap   |=========================       |
    1327.941     1522     975.6       45    SwPowerCap   |=========================       |
    1378.884     1507     968.8       45    SwPowerCap   |=========================       |
    1429.756     1507     968.8       45    SwPowerCap   |=========================       |
    1480.635     1402     961.1       45    SwPowerCap   |=======================         |
    1531.532     1402     961.1       45    SwPowerCap   |=======================         |
    1582.439     1492     976.6       45    SwPowerCap   |========================        |
    1633.505     1492     976.6       45    SwPowerCap   |========================        |
    1684.315     1485     971.8       45    SwPowerCap   |========================        |
    1735.182     1485     971.8       45    SwPowerCap   |========================        |
    1785.892     1455     982.8       44    SwPowerCap   |========================        |
    1836.715     1455     982.8       44    SwPowerCap   |========================        |
    1887.499     1432     970.1       44    SwPowerCap   |=======================         |
    1938.307     1432     970.1       44    SwPowerCap   |=======================         |
    1989.171     1507     971.7       44    SwPowerCap   |=========================       |
    2039.943     1507     971.7       44    SwPowerCap   |=========================       |
    2090.447     1530     971.7       45    SwPowerCap   |=========================       |
    2141.354     1530     971.7       45    SwPowerCap   |=========================       |
    2192.345     1507     977.1       45    SwPowerCap   |=========================       |
    2243.207     1507     977.1       45    SwPowerCap   |=========================       |
    2294.069     1515     976.8       45    SwPowerCap   |=========================       |
    2344.997     1515     976.8       45    SwPowerCap   |=========================       |
    2395.940     1402     973.2       44    SwPowerCap   |=======================         |
    2446.825     1402     973.2       44    SwPowerCap   |=======================         |
    2497.718     1455     969.2       44    SwPowerCap   |========================        |
    2548.553     1455     969.2       44    SwPowerCap   |========================        |
    2599.382     1455     973.5       44    SwPowerCap   |========================        |
    2650.370     1455     973.5       44    SwPowerCap   |========================        |
    2701.200     1537     968.7       45    SwPowerCap   |=========================       |
    2752.076     1537     968.7       45    SwPowerCap   |=========================       |
    2802.921     1500     968.2       45    SwPowerCap   |========================        |
    2853.787     1500     968.2       45    SwPowerCap   |========================        |
    2904.721     1462     976.1       45    SwPowerCap   |========================        |
    2955.568     1462     976.1       45    SwPowerCap   |========================        |
    3006.491     1545     971.7       45    SwPowerCap   |=========================       |
    3057.356     1477     971.7       45    SwPowerCap   |========================        |
    3108.277     1477     970.5       45    SwPowerCap   |========================        |
    3159.201     1492     970.5       45    SwPowerCap   |========================        |
    3210.079     1492     977.0       45    SwPowerCap   |========================        |
    3261.013     1455     966.7       45    SwPowerCap   |========================        |
    3311.981     1455     966.7       45    SwPowerCap   |========================        |
    3362.876     1492     968.3       46    SwPowerCap   |========================        |
    3413.804     1492     968.3       46    SwPowerCap   |========================        |
    3464.691     1402     972.4       46    SwPowerCap   |=======================         |
    3515.559     1402     972.4       46    SwPowerCap   |=======================         |
    3566.488     1492     966.2       45    SwPowerCap   |========================        |
    3617.370     1492     966.2       45    SwPowerCap   |========================        |
    3668.368     1507     972.0       45    SwPowerCap   |=========================       |
    3719.194     1507     972.0       45    SwPowerCap   |=========================       |
    3770.081     1537     967.8       46    SwPowerCap   |=========================       |
    3820.891     1537     967.8       46    SwPowerCap   |=========================       |
    3871.761     1447     970.6       45    SwPowerCap   |========================        |
    3922.707     1447     970.6       45    SwPowerCap   |========================        |
    3973.523     1462     976.4       45    SwPowerCap   |========================        |
Average Runtime: 798.288 us
Average Throughput: 1377.34 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 72 / 76, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 72: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 76: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4074.072 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3949 J (avg 969.3 W over window)
SM Clock: avg 1458.2 MHz sd 121.1 MHz min 1237 MHz max 1965 MHz
Power: avg 875.4 W min 249.626 W max 991.336 W
Temp: avg 49.6 C min 35 C max 52 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.267     1965     249.6       35          none   |================================|
      51.662     1965     282.8       42          none   |================================|
     102.683     1965     282.8       42          none   |================================|
     154.925     1485     356.8       45    SwPowerCap   |========================        |
     205.940     1485     356.8       45    SwPowerCap   |========================        |
     256.631     1477     436.6       46    SwPowerCap   |========================        |
     307.633     1477     436.6       46    SwPowerCap   |========================        |
     358.368     1515     513.1       48    SwPowerCap   |=========================       |
     409.331     1515     513.1       48    SwPowerCap   |=========================       |
     460.059     1372     584.7       48    SwPowerCap   |======================          |
     510.972     1372     584.7       48    SwPowerCap   |======================          |
     561.768     1372     642.4       47    SwPowerCap   |======================          |
     612.920     1372     642.4       47    SwPowerCap   |======================          |
     663.635     1537     735.1       49    SwPowerCap   |=========================       |
     714.570     1537     735.1       49    SwPowerCap   |=========================       |
     765.265     1485     795.6       50    SwPowerCap   |========================        |
     816.327     1485     795.6       50    SwPowerCap   |========================        |
     867.055     1425     871.9       49    SwPowerCap   |=======================         |
     917.998     1425     871.9       49    SwPowerCap   |=======================         |
     968.778     1372     935.0       49    SwPowerCap   |======================          |
    1019.837     1372     935.0       49    SwPowerCap   |======================          |
    1070.571     1365     991.3       49    SwPowerCap   |======================          |
    1121.574     1365     991.3       49    SwPowerCap   |======================          |
    1172.318     1447     962.6       49    SwPowerCap   |========================        |
    1223.275     1447     962.6       49    SwPowerCap   |========================        |
    1274.005     1447     979.5       50    SwPowerCap   |========================        |
    1324.895     1447     979.5       50    SwPowerCap   |========================        |
    1375.625     1380     976.1       49    SwPowerCap   |======================          |
    1426.477     1380     976.1       49    SwPowerCap   |======================          |
    1477.208     1530     971.8       51    SwPowerCap   |=========================       |
    1528.100     1530     971.8       51    SwPowerCap   |=========================       |
    1578.913     1507     983.7       51    SwPowerCap   |=========================       |
    1629.769     1507     983.7       51    SwPowerCap   |=========================       |
    1680.566     1545     979.8       51    SwPowerCap   |=========================       |
    1731.425     1545     979.8       51    SwPowerCap   |=========================       |
    1782.256     1305     960.6       49    SwPowerCap   |=====================           |
    1833.123     1305     960.6       49    SwPowerCap   |=====================           |
    1883.861     1552     965.7       51    SwPowerCap   |=========================       |
    1934.638     1395     965.7       51    SwPowerCap   |=======================         |
    1985.525     1395     966.8       50    SwPowerCap   |=======================         |
    2036.260     1552     966.8       50    SwPowerCap   |=========================       |
    2087.202     1552     977.9       51    SwPowerCap   |=========================       |
    2137.887     1440     979.9       51    SwPowerCap   |=======================         |
    2188.734     1440     979.9       51    SwPowerCap   |=======================         |
    2239.413     1447     983.0       52    SwPowerCap   |========================        |
    2290.322     1447     983.0       52    SwPowerCap   |========================        |
    2341.002     1237     975.7       49    SwPowerCap   |====================            |
    2391.941     1237     975.7       49    SwPowerCap   |====================            |
    2442.638     1447     959.5       50    SwPowerCap   |========================        |
    2493.515     1447     959.5       50    SwPowerCap   |========================        |
    2544.197     1455     957.4       51    SwPowerCap   |========================        |
    2595.256     1455     957.4       51    SwPowerCap   |========================        |
    2645.942     1500     960.1       51    SwPowerCap   |========================        |
    2696.852     1500     960.1       51    SwPowerCap   |========================        |
    2747.518     1342     970.3       50    SwPowerCap   |======================          |
    2798.514     1342     970.3       50    SwPowerCap   |======================          |
    2849.175     1432     959.3       50    SwPowerCap   |=======================         |
    2900.166     1432     959.3       50    SwPowerCap   |=======================         |
    2950.814     1447     972.4       52    SwPowerCap   |========================        |
    3001.704     1447     972.4       52    SwPowerCap   |========================        |
    3052.401     1500     967.9       52    SwPowerCap   |========================        |
    3108.293     1500     967.9       52    SwPowerCap   |========================        |
    3159.003     1395     967.4       51    SwPowerCap   |=======================         |
    3209.971     1395     967.4       51    SwPowerCap   |=======================         |
    3260.705     1402     970.9       51    SwPowerCap   |=======================         |
    3311.736     1402     970.9       51    SwPowerCap   |=======================         |
    3362.480     1485     970.9       52    SwPowerCap   |========================        |
    3413.504     1485     970.9       52    SwPowerCap   |========================        |
    3464.221     1417     990.4       52    SwPowerCap   |=======================         |
    3515.185     1417     990.4       52    SwPowerCap   |=======================         |
    3565.938     1485     987.4       52    SwPowerCap   |========================        |
    3616.828     1485     987.4       52    SwPowerCap   |========================        |
    3667.569     1447     990.2       51    SwPowerCap   |========================        |
    3718.512     1447     990.2       51    SwPowerCap   |========================        |
    3769.249     1395     982.4       51    SwPowerCap   |=======================         |
    3820.170     1395     982.4       51    SwPowerCap   |=======================         |
    3870.875     1477     991.1       52    SwPowerCap   |========================        |
    3921.811     1477     991.1       52    SwPowerCap   |========================        |
    3972.574     1342     975.1       50    SwPowerCap   |======================          |
    4023.503     1342     975.1       50    SwPowerCap   |======================          |
Average Runtime: 812.034 us
Average Throughput: 1354.02 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 70: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 78: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4066.120 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3956 J (avg 973.2 W over window)
SM Clock: avg 1484.2 MHz sd 113.8 MHz min 1327 MHz max 1965 MHz
Power: avg 873.7 W min 254.866 W max 987.207 W
Temp: avg 55.4 C min 42 C max 59 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.127     1965     254.9       42          none   |================================|
      51.330     1965     294.7       42          none   |================================|
     102.304     1965     294.7       42          none   |================================|
     153.138     1417     361.7       51    SwPowerCap   |=======================         |
     204.172     1417     361.7       51    SwPowerCap   |=======================         |
     255.003     1455     450.1       52    SwPowerCap   |========================        |
     306.155     1455     450.1       52    SwPowerCap   |========================        |
     356.951     1500     520.8       53    SwPowerCap   |========================        |
     408.066     1500     520.8       53    SwPowerCap   |========================        |
     458.899     1537     583.9       53    SwPowerCap   |=========================       |
     509.960     1537     583.9       53    SwPowerCap   |=========================       |
     560.776     1455     665.2       54    SwPowerCap   |========================        |
     611.792     1455     665.2       54    SwPowerCap   |========================        |
     662.575     1395     732.5       55    SwPowerCap   |=======================         |
     713.561     1395     732.5       55    SwPowerCap   |=======================         |
     764.371     1515     800.1       54    SwPowerCap   |=========================       |
     815.363     1515     800.1       54    SwPowerCap   |=========================       |
     866.235     1500     868.9       55    SwPowerCap   |========================        |
     917.075     1500     868.9       55    SwPowerCap   |========================        |
     967.926     1500     945.0       56    SwPowerCap   |========================        |
    1018.855     1500     945.0       56    SwPowerCap   |========================        |
    1069.804     1395     979.1       56    SwPowerCap   |=======================         |
    1120.636     1395     979.1       56    SwPowerCap   |=======================         |
    1171.645     1395     973.7       56    SwPowerCap   |=======================         |
    1224.542     1395     973.7       56    SwPowerCap   |=======================         |
    1275.419     1522     972.0       56    SwPowerCap   |=========================       |
    1326.333     1522     972.0       56    SwPowerCap   |=========================       |
    1377.235     1522     973.5       56    SwPowerCap   |=========================       |
    1428.113     1522     973.5       56    SwPowerCap   |=========================       |
    1478.954     1500     979.4       57    SwPowerCap   |========================        |
    1529.814     1500     979.4       57    SwPowerCap   |========================        |
    1580.579     1500     977.1       57    SwPowerCap   |========================        |
    1631.502     1500     977.1       57    SwPowerCap   |========================        |
    1682.387     1327     970.1       55    SwPowerCap   |======================          |
    1733.260     1327     970.1       55    SwPowerCap   |======================          |
    1784.173     1395     975.9       56    SwPowerCap   |=======================         |
    1835.044     1395     975.9       56    SwPowerCap   |=======================         |
    1886.083     1552     982.7       56    SwPowerCap   |=========================       |
    1936.953     1552     982.7       56    SwPowerCap   |=========================       |
    1988.852     1492     987.2       58    SwPowerCap   |========================        |
    2064.920     1395     975.3       56    SwPowerCap   |=======================         |
    2115.854     1395     975.3       56    SwPowerCap   |=======================         |
    2166.640     1500     981.0       57    SwPowerCap   |========================        |
    2216.699     1500     981.0       57    SwPowerCap   |========================        |
    2267.508     1395     980.8       57    SwPowerCap   |=======================         |
    2318.573     1395     980.8       57    SwPowerCap   |=======================         |
    2369.396     1500     969.7       56    SwPowerCap   |========================        |
    2420.538     1500     969.7       56    SwPowerCap   |========================        |
    2471.223     1447     973.5       57    SwPowerCap   |========================        |
    2522.235     1447     973.5       57    SwPowerCap   |========================        |
    2574.030     1447     966.2       56    SwPowerCap   |========================        |
    2625.064     1447     966.2       56    SwPowerCap   |========================        |
    2675.868     1470     980.7       57    SwPowerCap   |========================        |
    2726.833     1470     980.7       57    SwPowerCap   |========================        |
    2777.642     1357     978.9       56    SwPowerCap   |======================          |
    2828.722     1357     978.9       56    SwPowerCap   |======================          |
    2879.670     1522     972.3       56    SwPowerCap   |=========================       |
    2930.682     1522     972.3       56    SwPowerCap   |=========================       |
    2984.572     1395     958.1       56    SwPowerCap   |=======================         |
    3035.436     1395     958.1       56    SwPowerCap   |=======================         |
    3092.455     1425     965.9       57    SwPowerCap   |=======================         |
    3143.329     1425     965.9       57    SwPowerCap   |=======================         |
    3236.961     1470     966.3       57    SwPowerCap   |========================        |
    3289.903     1395     956.2       56    SwPowerCap   |=======================         |
    3352.968     1500     963.4       56    SwPowerCap   |========================        |
    3405.006     1500     963.4       56    SwPowerCap   |========================        |
    3455.749     1560     961.1       58    SwPowerCap   |=========================       |
    3506.701     1560     961.1       58    SwPowerCap   |=========================       |
    3557.410     1560     972.4       58    SwPowerCap   |=========================       |
    3608.237     1560     972.4       58    SwPowerCap   |=========================       |
    3658.969     1425     962.5       57    SwPowerCap   |=======================         |
    3709.923     1425     962.5       57    SwPowerCap   |=======================         |
    3760.654     1575     964.7       57    SwPowerCap   |==========================      |
    3811.744     1575     964.7       57    SwPowerCap   |==========================      |
    3862.599     1500     975.4       59    SwPowerCap   |========================        |
    3913.649     1500     975.4       59    SwPowerCap   |========================        |
    3964.371     1402     984.8       57    SwPowerCap   |=======================         |
    4015.388     1402     984.8       57    SwPowerCap   |=======================         |
Average Runtime: 812.898 us
Average Throughput: 1352.58 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 74 / 74, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 74: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4072.916 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3919 J (avg 962.3 W over window)
SM Clock: avg 1467.6 MHz sd 110.3 MHz min 1275 MHz max 1965 MHz
Power: avg 876.0 W min 242.722 W max 998.762 W
Temp: avg 49.2 C min 34 C max 52 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.170     1965     242.7       35          none   |================================|
      51.342     1965     242.7       35          none   |================================|
     101.567     1702     293.3       34          none   |============================    |
     152.478     1702     293.3       34          none   |============================    |
     203.509     1410     368.2       44    SwPowerCap   |=======================         |
     254.296     1410     368.2       44    SwPowerCap   |=======================         |
     305.332     1470     444.6       44    SwPowerCap   |========================        |
     356.077     1470     444.6       44    SwPowerCap   |========================        |
     406.998     1387     522.9       46    SwPowerCap   |=======================         |
     457.696     1387     522.9       46    SwPowerCap   |=======================         |
     516.734     1470     595.8       47    SwPowerCap   |========================        |
     567.468     1275     595.8       47    SwPowerCap   |=====================           |
     618.343     1275     660.9       47    SwPowerCap   |=====================           |
     668.639     1402     738.9       47    SwPowerCap   |=======================         |
     719.541     1402     738.9       47    SwPowerCap   |=======================         |
     770.235     1312     806.1       48    SwPowerCap   |=====================           |
     821.034     1312     806.1       48    SwPowerCap   |=====================           |
     872.861     1485     882.0       48    SwPowerCap   |========================        |
     923.761     1485     882.0       48    SwPowerCap   |========================        |
     974.651     1522     952.1       48    SwPowerCap   |=========================       |
    1025.565     1522     952.1       48    SwPowerCap   |=========================       |
    1076.463     1425     991.5       51    SwPowerCap   |=======================         |
    1127.337     1425     991.5       51    SwPowerCap   |=======================         |
    1177.533     1365     982.5       50    SwPowerCap   |======================          |
    1228.312     1365     982.5       50    SwPowerCap   |======================          |
    1279.170     1485     980.7       49    SwPowerCap   |========================        |
    1329.891     1485     980.7       49    SwPowerCap   |========================        |
    1380.731     1477     973.1       50    SwPowerCap   |========================        |
    1431.466     1477     973.1       50    SwPowerCap   |========================        |
    1482.313     1507     977.4       50    SwPowerCap   |=========================       |
    1533.167     1507     977.4       50    SwPowerCap   |=========================       |
    1584.002     1522     978.9       51    SwPowerCap   |=========================       |
    1634.871     1522     978.9       51    SwPowerCap   |=========================       |
    1685.595     1530     984.7       51    SwPowerCap   |=========================       |
    1736.553     1530     984.7       51    SwPowerCap   |=========================       |
    1787.305     1515     994.0       51    SwPowerCap   |=========================       |
    1838.158     1515     994.0       51    SwPowerCap   |=========================       |
    1888.926     1425     991.3       51    SwPowerCap   |=======================         |
    1939.791     1425     991.3       51    SwPowerCap   |=======================         |
    1990.585     1402     998.8       51    SwPowerCap   |=======================         |
    2041.398     1402     998.8       51    SwPowerCap   |=======================         |
    2092.253     1425     986.5       51    SwPowerCap   |=======================         |
    2143.239     1425     986.5       51    SwPowerCap   |=======================         |
    2194.049     1402     975.7       50    SwPowerCap   |=======================         |
    2244.779     1402     975.7       50    SwPowerCap   |=======================         |
    2295.451     1522     978.0       50    SwPowerCap   |=========================       |
    2346.196     1522     978.0       50    SwPowerCap   |=========================       |
    2396.977     1432     978.0       51    SwPowerCap   |=======================         |
    2447.794     1432     978.0       51    SwPowerCap   |=======================         |
    2498.612     1507     981.9       52    SwPowerCap   |=========================       |
    2549.445     1507     981.9       52    SwPowerCap   |=========================       |
    2600.158     1425     978.4       51    SwPowerCap   |=======================         |
    2650.982     1425     978.4       51    SwPowerCap   |=======================         |
    2701.672     1320     976.9       51    SwPowerCap   |=====================           |
    2752.461     1320     976.9       51    SwPowerCap   |=====================           |
    2803.190     1515     968.3       50    SwPowerCap   |=========================       |
    2853.993     1515     968.3       50    SwPowerCap   |=========================       |
    2904.809     1515     967.6       51    SwPowerCap   |=========================       |
    2955.609     1515     967.6       51    SwPowerCap   |=========================       |
    3006.470     1455     969.3       52    SwPowerCap   |========================        |
    3057.232     1455     969.3       52    SwPowerCap   |========================        |
    3108.021     1455     979.9       52    SwPowerCap   |========================        |
    3158.972     1455     979.9       52    SwPowerCap   |========================        |
    3209.731     1440     976.7       51    SwPowerCap   |=======================         |
    3260.555     1440     976.7       51    SwPowerCap   |=======================         |
    3311.337     1410     983.3       52    SwPowerCap   |=======================         |
    3362.071     1410     983.3       52    SwPowerCap   |=======================         |
    3412.871     1380     972.0       51    SwPowerCap   |======================          |
    3463.722     1380     972.0       51    SwPowerCap   |======================          |
    3514.628     1552     968.9       51    SwPowerCap   |=========================       |
    3565.265     1552     968.9       51    SwPowerCap   |=========================       |
    3616.145     1515     969.0       52    SwPowerCap   |=========================       |
    3666.801     1515     969.0       52    SwPowerCap   |=========================       |
    3717.617     1432     970.2       52    SwPowerCap   |=======================         |
    3768.476     1522     970.2       52    SwPowerCap   |=========================       |
    3819.339     1522     972.5       51    SwPowerCap   |=========================       |
    3869.986     1372     972.5       51    SwPowerCap   |======================          |
    3920.923     1372     971.7       52    SwPowerCap   |======================          |
    3971.536     1507     969.2       51    SwPowerCap   |=========================       |
    4022.478     1507     969.2       51    SwPowerCap   |=========================       |
Average Runtime: 807.651 us
Average Throughput: 1361.37 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 76 / 72, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 76: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 72: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4094.043 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3933 J (avg 960.7 W over window)
SM Clock: avg 1492.2 MHz sd 99.9 MHz min 1342 MHz max 1965 MHz
Power: avg 873.1 W min 250.983 W max 990.011 W
Temp: avg 52.7 C min 38 C max 56 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.287     1965     251.0       38          none   |================================|
      52.045     1965     251.0       38          none   |================================|
     102.335     1567     311.6       38          none   |==========================      |
     152.852     1567     311.6       38          none   |==========================      |
     203.924     1500     387.6       47    SwPowerCap   |========================        |
     254.437     1500     387.6       47    SwPowerCap   |========================        |
     304.842     1552     454.6       48    SwPowerCap   |=========================       |
     355.482     1552     454.6       48    SwPowerCap   |=========================       |
     405.692     1560     539.8       51    SwPowerCap   |=========================       |
     456.394     1560     539.8       51    SwPowerCap   |=========================       |
     506.467     1567     615.9       51    SwPowerCap   |==========================      |
     557.371     1567     615.9       51    SwPowerCap   |==========================      |
     607.650     1440     677.1       51    SwPowerCap   |=======================         |
     658.675     1440     677.1       51    SwPowerCap   |=======================         |
     708.932     1455     755.4       52    SwPowerCap   |========================        |
     759.180     1455     755.4       52    SwPowerCap   |========================        |
     809.423     1507     824.0       52    SwPowerCap   |=========================       |
     859.569     1507     824.0       52    SwPowerCap   |=========================       |
     910.237     1492     880.0       52    SwPowerCap   |========================        |
     960.659     1492     880.0       52    SwPowerCap   |========================        |
    1011.651     1455     963.9       52    SwPowerCap   |========================        |
    1062.739     1455     963.9       52    SwPowerCap   |========================        |
    1112.989     1530     979.2       53    SwPowerCap   |=========================       |
    1163.221     1530     979.2       53    SwPowerCap   |=========================       |
    1213.766     1515     974.9       53    SwPowerCap   |=========================       |
    1264.784     1515     974.9       53    SwPowerCap   |=========================       |
    1315.130     1515     974.8       53    SwPowerCap   |=========================       |
    1365.886     1515     974.8       53    SwPowerCap   |=========================       |
    1416.135     1485     979.3       55    SwPowerCap   |========================        |
    1466.436     1485     979.3       55    SwPowerCap   |========================        |
    1517.518     1365     966.4       53    SwPowerCap   |======================          |
    1567.627     1365     966.4       53    SwPowerCap   |======================          |
    1617.856     1477     965.8       53    SwPowerCap   |========================        |
    1668.566     1477     965.8       53    SwPowerCap   |========================        |
    1718.944     1470     972.3       55    SwPowerCap   |========================        |
    1769.713     1470     972.3       55    SwPowerCap   |========================        |
    1820.304     1380     972.8       54    SwPowerCap   |======================          |
    1870.506     1380     972.8       54    SwPowerCap   |======================          |
    1920.689     1537     979.4       53    SwPowerCap   |=========================       |
    1970.869     1537     979.4       53    SwPowerCap   |=========================       |
    2021.854     1597     983.0       56    SwPowerCap   |==========================      |
    2072.759     1597     983.0       56    SwPowerCap   |==========================      |
    2123.014     1432     977.3       55    SwPowerCap   |=======================         |
    2173.241     1432     977.3       55    SwPowerCap   |=======================         |
    2223.922     1432     990.0       55    SwPowerCap   |=======================         |
    2274.917     1432     990.0       55    SwPowerCap   |=======================         |
    2325.280     1342     985.2       55    SwPowerCap   |======================          |
    2376.267     1342     985.2       55    SwPowerCap   |======================          |
    2426.537     1500     969.8       53    SwPowerCap   |========================        |
    2476.802     1500     969.8       53    SwPowerCap   |========================        |
    2527.901     1350     974.8       55    SwPowerCap   |======================          |
    2578.143     1350     974.8       55    SwPowerCap   |======================          |
    2628.720     1500     979.9       54    SwPowerCap   |========================        |
    2679.420     1500     979.9       54    SwPowerCap   |========================        |
    2730.044     1380     971.1       54    SwPowerCap   |======================          |
    2780.599     1380     971.1       54    SwPowerCap   |======================          |
    2830.923     1492     977.3       54    SwPowerCap   |========================        |
    2881.718     1492     977.3       54    SwPowerCap   |========================        |
    2931.932     1507     968.5       54    SwPowerCap   |=========================       |
    2982.156     1507     968.5       54    SwPowerCap   |=========================       |
    3032.793     1560     976.0       55    SwPowerCap   |=========================       |
    3083.241     1440     976.0       55    SwPowerCap   |=======================         |
    3133.686     1440     972.1       56    SwPowerCap   |=======================         |
    3183.863     1530     972.1       56    SwPowerCap   |=========================       |
    3234.560     1530     967.9       55    SwPowerCap   |=========================       |
    3284.975     1470     967.9       55    SwPowerCap   |========================        |
    3335.592     1470     970.3       55    SwPowerCap   |========================        |
    3386.237     1380     973.1       55    SwPowerCap   |======================          |
    3436.846     1380     973.1       54    SwPowerCap   |======================          |
    3487.186     1380     966.3       54    SwPowerCap   |======================          |
    3537.720     1380     966.3       54    SwPowerCap   |======================          |
    3588.005     1522     960.2       54    SwPowerCap   |=========================       |
    3638.743     1522     960.2       54    SwPowerCap   |=========================       |
    3689.484     1500     963.1       54    SwPowerCap   |========================        |
    3740.506     1500     963.1       54    SwPowerCap   |========================        |
    3790.891     1455     953.9       54    SwPowerCap   |========================        |
    3841.405     1455     953.9       54    SwPowerCap   |========================        |
    3892.072     1605     975.6       55    SwPowerCap   |==========================      |
    3942.553     1605     975.6       55    SwPowerCap   |==========================      |
    3993.320     1507     963.9       56    SwPowerCap   |=========================       |
    4043.812     1507     963.9       56    SwPowerCap   |=========================       |
Average Runtime: 819.616 us
Average Throughput: 1341.5 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 76 / 72, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 76: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 72: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4106.548 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3975 J (avg 968.0 W over window)
SM Clock: avg 1463.9 MHz sd 108.2 MHz min 1297 MHz max 1965 MHz
Power: avg 879.7 W min 251.104 W max 994.739 W
Temp: avg 53.3 C min 39 C max 56 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.261     1965     251.1       39          none   |================================|
      75.151     1965     251.1       39          none   |================================|
     126.033     1537     331.0       48    SwPowerCap   |=========================       |
     176.948     1537     331.0       48    SwPowerCap   |=========================       |
     227.825     1492     411.7       49    SwPowerCap   |========================        |
     278.742     1492     411.7       49    SwPowerCap   |========================        |
     338.697     1537     488.3       51    SwPowerCap   |=========================       |
     389.665     1537     488.3       51    SwPowerCap   |=========================       |
     440.393     1492     568.1       52    SwPowerCap   |========================        |
     491.279     1492     568.1       52    SwPowerCap   |========================        |
     541.954     1522     642.3       53    SwPowerCap   |=========================       |
     594.913     1522     642.3       53    SwPowerCap   |=========================       |
     645.650     1297     710.7       52    SwPowerCap   |=====================           |
     696.552     1297     710.7       52    SwPowerCap   |=====================           |
     747.283     1297     777.3       52    SwPowerCap   |=====================           |
     798.207     1500     777.3       52    SwPowerCap   |========================        |
     848.945     1500     845.2       52    SwPowerCap   |========================        |
     899.791     1492     845.2       52    SwPowerCap   |========================        |
     950.599     1492     913.5       54    SwPowerCap   |========================        |
    1000.637     1297     994.7       54    SwPowerCap   |=====================           |
    1059.481     1297     994.7       53    SwPowerCap   |=====================           |
    1110.377     1485     991.7       54    SwPowerCap   |========================        |
    1161.035     1485     991.7       54    SwPowerCap   |========================        |
    1211.955     1470     988.7       54    SwPowerCap   |========================        |
    1262.607     1470     988.7       54    SwPowerCap   |========================        |
    1313.563     1305     982.1       54    SwPowerCap   |=====================           |
    1364.225     1305     982.1       54    SwPowerCap   |=====================           |
    1415.167     1507     976.0       53    SwPowerCap   |=========================       |
    1465.826     1507     976.0       53    SwPowerCap   |=========================       |
    1516.786     1492     971.2       54    SwPowerCap   |========================        |
    1567.443     1492     971.2       54    SwPowerCap   |========================        |
    1618.303     1537     981.8       55    SwPowerCap   |=========================       |
    1668.985     1537     981.8       55    SwPowerCap   |=========================       |
    1719.846     1305     988.4       55    SwPowerCap   |=====================           |
    1770.476     1305     988.4       55    SwPowerCap   |=====================           |
    1821.285     1447     993.4       54    SwPowerCap   |========================        |
    1871.970     1447     993.4       54    SwPowerCap   |========================        |
    1922.823     1507     982.9       55    SwPowerCap   |=========================       |
    1973.643     1507     982.9       55    SwPowerCap   |=========================       |
    2024.477     1522     993.5       55    SwPowerCap   |=========================       |
    2075.227     1522     993.5       55    SwPowerCap   |=========================       |
    2126.035     1447     989.3       54    SwPowerCap   |========================        |
    2176.826     1447     989.3       54    SwPowerCap   |========================        |
    2227.598     1530     977.4       53    SwPowerCap   |=========================       |
    2278.334     1530     977.4       53    SwPowerCap   |=========================       |
    2329.099     1402     974.7       54    SwPowerCap   |=======================         |
    2379.896     1402     974.7       54    SwPowerCap   |=======================         |
    2430.718     1455     975.9       54    SwPowerCap   |========================        |
    2481.489     1455     975.9       54    SwPowerCap   |========================        |
    2532.303     1365     968.4       54    SwPowerCap   |======================          |
    2583.098     1365     968.4       54    SwPowerCap   |======================          |
    2633.827     1440     961.7       54    SwPowerCap   |=======================         |
    2684.627     1440     961.7       54    SwPowerCap   |=======================         |
    2735.330     1372     961.1       55    SwPowerCap   |======================          |
    2786.100     1372     961.1       55    SwPowerCap   |======================          |
    2836.831     1530     957.8       54    SwPowerCap   |=========================       |
    2887.543     1530     957.8       54    SwPowerCap   |=========================       |
    2938.362     1455     961.9       54    SwPowerCap   |========================        |
    2989.191     1455     961.9       54    SwPowerCap   |========================        |
    3039.980     1432     949.8       54    SwPowerCap   |=======================         |
    3090.706     1432     949.8       54    SwPowerCap   |=======================         |
    3141.459     1560     956.4       55    SwPowerCap   |=========================       |
    3192.231     1560     956.4       55    SwPowerCap   |=========================       |
    3243.042     1447     964.6       55    SwPowerCap   |========================        |
    3293.889     1447     964.6       55    SwPowerCap   |========================        |
    3344.718     1432     969.1       54    SwPowerCap   |=======================         |
    3395.524     1432     969.1       54    SwPowerCap   |=======================         |
    3446.337     1417     961.0       54    SwPowerCap   |=======================         |
    3497.179     1417     961.0       54    SwPowerCap   |=======================         |
    3547.982     1447     977.6       56    SwPowerCap   |========================        |
    3598.833     1447     977.6       56    SwPowerCap   |========================        |
    3649.578     1372     975.9       55    SwPowerCap   |======================          |
    3700.390     1372     975.9       55    SwPowerCap   |======================          |
    3751.062     1372     964.9       55    SwPowerCap   |======================          |
    3801.905     1507     964.9       55    SwPowerCap   |=========================       |
    3852.588     1507     965.4       54    SwPowerCap   |=========================       |
    3903.468     1402     962.3       54    SwPowerCap   |=======================         |
    3954.087     1402     962.3       54    SwPowerCap   |=======================         |
    4004.966     1500     967.0       54    SwPowerCap   |========================        |
    4055.622     1500     967.0       54    SwPowerCap   |========================        |
Average Runtime: 821.017 us
Average Throughput: 1339.21 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Die SMs: 70 / 78, task rows: 8 / 8
Allocated device memory
Initialized device memory
cuBLASLt M 4096 SMs 70: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
cuBLASLt M 4096 SMs 78: algo 66, tile 513, stages 35, cluster shape 9, split-k 1
Window: 4171.951 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4047 J (avg 970.3 W over window)
SM Clock: avg 1454.6 MHz sd 126.9 MHz min 1237 MHz max 1965 MHz
Power: avg 874.1 W min 255.048 W max 986.994 W
Temp: avg 50.0 C min 36 C max 53 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.286     1965     255.0       36          none   |================================|
      52.090     1965     271.4       44          none   |================================|
     102.845     1965     271.4       44          none   |================================|
     153.791     1462     347.2       45          none   |========================        |
     204.555     1462     347.2       45          none   |========================        |
     255.532     1530     424.2       47    SwPowerCap   |=========================       |
     306.268     1530     424.2       47    SwPowerCap   |=========================       |
     357.179     1560     499.2       49    SwPowerCap   |=========================       |
     407.912     1560     499.2       49    SwPowerCap   |=========================       |
     458.806     1515     575.2       49    SwPowerCap   |=========================       |
     509.544     1515     575.2       49    SwPowerCap   |=========================       |
     560.472     1335     642.8       48    SwPowerCap   |======================          |
     611.210     1335     642.8       48    SwPowerCap   |======================          |
     662.240     1485     714.8       48    SwPowerCap   |========================        |
     712.963     1485     714.8       48    SwPowerCap   |========================        |
     763.973     1492     782.4       50    SwPowerCap   |========================        |
     814.715     1492     782.4       50    SwPowerCap   |========================        |
     865.723     1372     857.3       50    SwPowerCap   |======================          |
     916.459     1372     857.3       50    SwPowerCap   |======================          |
     967.473     1515     929.7       50    SwPowerCap   |=========================       |
    1018.230     1515     929.7       50    SwPowerCap   |=========================       |
    1069.238     1492     981.3       50    SwPowerCap   |========================        |
    1119.965     1492     981.3       50    SwPowerCap   |========================        |
    1170.925     1395     979.3       50    SwPowerCap   |=======================         |
    1221.657     1395     979.3       50    SwPowerCap   |=======================         |
    1272.680     1447     975.2       50    SwPowerCap   |========================        |
    1323.411     1447     975.2       50    SwPowerCap   |========================        |
    1374.308     1530     979.6       50    SwPowerCap   |=========================       |
    1425.107     1530     979.6       50    SwPowerCap   |=========================       |
    1476.036     1372     975.5       50    SwPowerCap   |======================          |
    1526.870     1372     975.5       50    SwPowerCap   |======================          |
    1577.817     1395     971.0       50    SwPowerCap   |=======================         |
    1628.621     1395     971.0       50    SwPowerCap   |=======================         |
    1679.478     1455     976.0       51    SwPowerCap   |========================        |
    1730.309     1237     976.0       51    SwPowerCap   |====================            |
    1781.280     1237     971.3       49    SwPowerCap   |====================            |
    1832.179     1500     971.3       49    SwPowerCap   |========================        |
    1883.080     1500     967.9       50    SwPowerCap   |========================        |
    1933.987     1537     966.9       52    SwPowerCap   |=========================       |
    1984.847     1537     966.9       52    SwPowerCap   |=========================       |
    2035.784     1477     980.6       52    SwPowerCap   |========================        |
    2086.717     1477     980.6       52    SwPowerCap   |========================        |
    2137.582     1237     968.1       50    SwPowerCap   |====================            |
    2188.579     1237     968.1       50    SwPowerCap   |====================            |
    2239.554     1335     971.1       50    SwPowerCap   |======================          |
    2290.484     1335     971.1       50    SwPowerCap   |======================          |
    2341.424     1335     960.1       50    SwPowerCap   |======================          |
    2392.167     1335     960.1       50    SwPowerCap   |======================          |
    2443.067     1500     966.5       51    SwPowerCap   |========================        |
    2493.823     1500     966.5       51    SwPowerCap   |========================        |
    2544.696     1425     972.5       51    SwPowerCap   |=======================         |
    2595.530     1425     972.5       51    SwPowerCap   |=======================         |
    2646.404     1477     966.8       50    SwPowerCap   |========================        |
    2697.270     1477     966.8       50    SwPowerCap   |========================        |
    2748.118     1432     974.9       50    SwPowerCap   |=======================         |
    2798.967     1432     974.9       50    SwPowerCap   |=======================         |
    2849.851     1372     969.0       50    SwPowerCap   |======================          |
    2900.721     1372     969.0       50    SwPowerCap   |======================          |
    2951.594     1485     970.7       51    SwPowerCap   |========================        |
    3002.487     1485     970.7       51    SwPowerCap   |========================        |
    3053.358     1305     960.3       50    SwPowerCap   |=====================           |
    3104.239     1305     960.3       50    SwPowerCap   |=====================           |
    3155.039     1305     957.5       50    SwPowerCap   |=====================           |
    3205.935     1305     957.5       50    SwPowerCap   |=====================           |
    3256.796     1522     967.1       52    SwPowerCap   |=========================       |
    3307.678     1522     967.1       52    SwPowerCap   |=========================       |
    3358.495     1432     974.4       52    SwPowerCap   |=======================         |
    3409.324     1432     974.4       52    SwPowerCap   |=======================         |
    3460.215     1447     972.0       52    SwPowerCap   |========================        |
    3510.974     1447     972.0       52    SwPowerCap   |========================        |
    3561.860     1440     971.3       52    SwPowerCap   |=======================         |
    3612.666     1440     971.3       52    SwPowerCap   |=======================         |
    3663.542     1492     971.9       52    SwPowerCap   |========================        |
    3714.384     1492     971.9       52    SwPowerCap   |========================        |
    3765.233     1492     974.7       53    SwPowerCap   |========================        |
    3816.063     1492     974.7       53    SwPowerCap   |========================        |
    3866.936     1402     986.0       52    SwPowerCap   |=======================         |
    3917.667     1402     986.0       52    SwPowerCap   |=======================         |
    3968.632     1440     987.0       52    SwPowerCap   |=======================         |
    4019.334     1440     987.0       52    SwPowerCap   |=======================         |
    4070.384     1440     983.7       52    SwPowerCap   |=======================         |
    4121.093     1440     983.7       52    SwPowerCap   |=======================         |
Average Runtime: 827.257 us
Average Throughput: 1329.1 TFLOP/s
```

</details>

### 16384x4096x16384

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 4096 * 16384
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 3966.263 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3881 J (avg 978.7 W over window)
SM Clock: avg 1461.8 MHz sd 119.2 MHz min 1342 MHz max 1965 MHz
Power: avg 880.9 W min 249.325 W max 1008.87 W
Temp: avg 50.8 C min 37 C max 53 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.255     1965     249.6       37          none   |================================|
      51.759     1965     249.3       37          none   |================================|
     102.543     1965     249.3       37          none   |================================|
     153.362     1477     333.5       44          none   |========================        |
     204.149     1477     333.5       44          none   |========================        |
     255.170     1575     409.5       47    SwPowerCap   |==========================      |
     306.016     1470     409.5       47    SwPowerCap   |========================        |
     356.855     1470     481.3       48    SwPowerCap   |========================        |
     407.630     1455     481.3       48    SwPowerCap   |========================        |
     458.452     1455     561.5       50    SwPowerCap   |========================        |
     509.262     1440     635.0       50    SwPowerCap   |=======================         |
     560.082     1440     635.0       50    SwPowerCap   |=======================         |
     610.892     1402     710.8       50    SwPowerCap   |=======================         |
     661.707     1402     710.8       50    SwPowerCap   |=======================         |
     712.509     1440     770.4       50    SwPowerCap   |=======================         |
     763.322     1440     770.4       50    SwPowerCap   |=======================         |
     814.143     1342     852.9       50    SwPowerCap   |======================          |
     864.951     1342     852.9       50    SwPowerCap   |======================          |
     915.769     1500     927.3       50    SwPowerCap   |========================        |
     966.519     1500     927.3       50    SwPowerCap   |========================        |
    1017.272     1462    1008.9       52    SwPowerCap   |========================        |
    1068.005     1462    1008.9       52    SwPowerCap   |========================        |
    1118.767     1507     995.6       52    SwPowerCap   |=========================       |
    1169.521     1507     995.6       52    SwPowerCap   |=========================       |
    1220.271     1342     997.9       52    SwPowerCap   |======================          |
    1271.295     1342     997.9       52    SwPowerCap   |======================          |
    1322.146     1395     997.4       51    SwPowerCap   |=======================         |
    1372.997     1395     997.4       51    SwPowerCap   |=======================         |
    1423.861     1477     990.3       51    SwPowerCap   |========================        |
    1474.742     1477     990.3       51    SwPowerCap   |========================        |
    1525.595     1342     986.6       52    SwPowerCap   |======================          |
    1576.434     1342     986.6       52    SwPowerCap   |======================          |
    1627.306     1545     982.1       52    SwPowerCap   |=========================       |
    1678.154     1545     982.1       52    SwPowerCap   |=========================       |
    1728.994     1440     985.4       52    SwPowerCap   |=======================         |
    1779.797     1440     985.4       52    SwPowerCap   |=======================         |
    1830.656     1342     988.8       52    SwPowerCap   |======================          |
    1881.493     1342     988.8       52    SwPowerCap   |======================          |
    1932.260     1530     986.1       51    SwPowerCap   |=========================       |
    1982.976     1530     986.1       51    SwPowerCap   |=========================       |
    2033.705     1530     981.9       52    SwPowerCap   |=========================       |
    2084.420     1530     981.9       52    SwPowerCap   |=========================       |
    2135.227     1485     987.7       53    SwPowerCap   |========================        |
    2186.052     1485     987.7       53    SwPowerCap   |========================        |
    2236.932     1387     978.6       52    SwPowerCap   |=======================         |
    2287.971     1387     978.6       52    SwPowerCap   |=======================         |
    2338.870     1342     977.4       52    SwPowerCap   |======================          |
    2389.662     1342     977.4       52    SwPowerCap   |======================          |
    2440.473     1485     974.9       52    SwPowerCap   |========================        |
    2491.285     1485     974.9       52    SwPowerCap   |========================        |
    2542.158     1515     984.7       53    SwPowerCap   |=========================       |
    2592.999     1515     984.7       53    SwPowerCap   |=========================       |
    2643.857     1477     984.2       53    SwPowerCap   |========================        |
    2694.683     1477     984.2       53    SwPowerCap   |========================        |
    2745.565     1515     984.7       52    SwPowerCap   |=========================       |
    2796.429     1515     984.7       52    SwPowerCap   |=========================       |
    2847.318     1402     982.7       53    SwPowerCap   |=======================         |
    2898.150     1402     982.7       53    SwPowerCap   |=======================         |
    2948.957     1500     984.0       52    SwPowerCap   |========================        |
    2999.736     1500     984.0       52    SwPowerCap   |========================        |
    3050.499     1402     985.6       53    SwPowerCap   |=======================         |
    3101.243     1402     985.6       53    SwPowerCap   |=======================         |
    3152.148     1357     977.3       52    SwPowerCap   |======================          |
    3202.943     1357     977.3       52    SwPowerCap   |======================          |
    3254.015     1477     978.2       52    SwPowerCap   |========================        |
    3304.870     1477     978.2       52    SwPowerCap   |========================        |
    3355.774     1485     984.5       53    SwPowerCap   |========================        |
    3406.605     1485     984.5       53    SwPowerCap   |========================        |
    3457.429     1515     993.5       53    SwPowerCap   |=========================       |
    3508.282     1342     993.5       53    SwPowerCap   |======================          |
    3559.153     1342     983.2       53    SwPowerCap   |======================          |
    3610.036     1447     983.2       53    SwPowerCap   |========================        |
    3660.908     1447     980.6       52    SwPowerCap   |========================        |
    3711.812     1365     977.0       52    SwPowerCap   |======================          |
    3762.681     1365     977.0       52    SwPowerCap   |======================          |
    3813.559     1425     981.4       52    SwPowerCap   |=======================         |
    3864.413     1425     981.4       52    SwPowerCap   |=======================         |
    3915.274     1342     977.6       52    SwPowerCap   |======================          |
Average Runtime: 1586.62 us
Average Throughput: 1385.98 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
Window: 3761.247 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3703 J (avg 984.6 W over window)
SM Clock: avg 1378.0 MHz sd 100.8 MHz min 1290 MHz max 1965 MHz
Power: avg 889.0 W min 245.435 W max 1017.98 W
Temp: avg 51.0 C min 38 C max 52 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.139     1965     245.4       38          none   |================================|
      51.512     1965     245.4       38          none   |================================|
     102.372     1477     293.0       45          none   |========================        |
     153.204     1357     293.0       45          none   |======================          |
     204.009     1357     373.7       47    SwPowerCap   |======================          |
     254.826     1417     453.6       47    SwPowerCap   |=======================         |
     305.636     1417     453.6       49    SwPowerCap   |=======================         |
     356.388     1402     531.8       50    SwPowerCap   |=======================         |
     407.199     1402     531.8       50    SwPowerCap   |=======================         |
     457.908     1410     596.9       51    SwPowerCap   |=======================         |
     508.671     1410     596.9       51    SwPowerCap   |=======================         |
     559.573     1290     686.3       51    SwPowerCap   |=====================           |
     610.287     1290     686.3       51    SwPowerCap   |=====================           |
     661.107     1342     759.1       51    SwPowerCap   |======================          |
     711.884     1342     759.1       51    SwPowerCap   |======================          |
     762.701     1350     820.4       51    SwPowerCap   |======================          |
     813.544     1350     820.4       51    SwPowerCap   |======================          |
     864.363     1357     907.6       51    SwPowerCap   |======================          |
     915.165     1357     907.6       51    SwPowerCap   |======================          |
     965.996     1372     968.6       52    SwPowerCap   |======================          |
    1016.837     1372     968.6       52    SwPowerCap   |======================          |
    1067.669     1372    1018.0       52    SwPowerCap   |======================          |
    1118.494     1372    1018.0       52    SwPowerCap   |======================          |
    1169.363     1357    1007.1       51    SwPowerCap   |======================          |
    1220.193     1357    1007.1       51    SwPowerCap   |======================          |
    1271.036     1357    1003.4       52    SwPowerCap   |======================          |
    1321.900     1357    1003.4       52    SwPowerCap   |======================          |
    1372.637     1357     999.2       52    SwPowerCap   |======================          |
    1423.499     1357     999.2       52    SwPowerCap   |======================          |
    1474.230     1365     994.5       52    SwPowerCap   |======================          |
    1525.013     1365     994.5       52    SwPowerCap   |======================          |
    1575.785     1357     993.5       52    SwPowerCap   |======================          |
    1626.513     1357     993.5       52    SwPowerCap   |======================          |
    1677.340     1357     997.6       52    SwPowerCap   |======================          |
    1728.126     1357     997.6       52    SwPowerCap   |======================          |
    1778.956     1372     999.2       52    SwPowerCap   |======================          |
    1829.788     1372     999.2       52    SwPowerCap   |======================          |
    1880.636     1357     999.2       52    SwPowerCap   |======================          |
    1931.496     1357     999.2       52    SwPowerCap   |======================          |
    1982.285     1357     998.0       52    SwPowerCap   |======================          |
    2033.137     1357     998.0       52    SwPowerCap   |======================          |
    2083.986     1365     997.0       52    SwPowerCap   |======================          |
    2134.818     1365     997.0       52    SwPowerCap   |======================          |
    2185.663     1342     997.0       52    SwPowerCap   |======================          |
    2236.519     1342     997.0       52    SwPowerCap   |======================          |
    2287.346     1357     997.0       52    SwPowerCap   |======================          |
    2338.182     1357     997.0       52    SwPowerCap   |======================          |
    2388.963     1357     997.0       52    SwPowerCap   |======================          |
    2439.801     1357     997.0       52    SwPowerCap   |======================          |
    2490.535     1342     997.0       52    SwPowerCap   |======================          |
    2541.446     1342     997.0       52    SwPowerCap   |======================          |
    2592.225     1357     996.3       52    SwPowerCap   |======================          |
    2642.961     1357     996.3       52    SwPowerCap   |======================          |
    2693.719     1365     995.9       52    SwPowerCap   |======================          |
    2744.491     1365     995.9       52    SwPowerCap   |======================          |
    2795.193     1342     996.1       52    SwPowerCap   |======================          |
    2846.081     1342     996.1       52    SwPowerCap   |======================          |
    2896.777     1357     995.7       52    SwPowerCap   |======================          |
    2947.726     1357     995.7       52    SwPowerCap   |======================          |
    2998.433     1372     996.0       52    SwPowerCap   |======================          |
    3049.381     1372     996.0       52    SwPowerCap   |======================          |
    3100.080     1365     995.7       52    SwPowerCap   |======================          |
    3151.043     1365     995.7       52    SwPowerCap   |======================          |
    3201.741     1342     995.5       52    SwPowerCap   |======================          |
    3252.686     1342     995.5       52    SwPowerCap   |======================          |
    3303.376     1342     995.0       52    SwPowerCap   |======================          |
    3354.270     1357     995.0       52    SwPowerCap   |======================          |
    3404.971     1357     995.4       52    SwPowerCap   |======================          |
    3455.807     1357     995.4       52    SwPowerCap   |======================          |
    3506.510     1357     995.2       52    SwPowerCap   |======================          |
    3557.369     1357     995.0       52    SwPowerCap   |======================          |
    3608.083     1357     995.0       52    SwPowerCap   |======================          |
    3658.937     1372     996.0       52    SwPowerCap   |======================          |
    3709.647     1372     996.0       52    SwPowerCap   |======================          |
Average Runtime: 1509.67 us
Average Throughput: 1456.63 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
Window: 3813.672 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3796 J (avg 995.5 W over window)
SM Clock: avg 1377.7 MHz sd 120.8 MHz min 1335 MHz max 1965 MHz
Power: avg 890.4 W min 259.131 W max 1011.89 W
Temp: avg 60.1 C min 46 C max 62 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.148     1965     259.1       46          none   |================================|
      51.248     1965     292.2       46          none   |================================|
     102.139     1965     292.2       46          none   |================================|
     153.027     1372     373.7       56    SwPowerCap   |======================          |
     203.903     1372     373.7       56    SwPowerCap   |======================          |
     254.739     1395     451.5       57    SwPowerCap   |=======================         |
     305.616     1395     451.5       57    SwPowerCap   |=======================         |
     356.643     1402     532.3       58    SwPowerCap   |=======================         |
     407.528     1402     532.3       58    SwPowerCap   |=======================         |
     458.370     1387     610.1       59    SwPowerCap   |=======================         |
     509.178     1387     610.1       59    SwPowerCap   |=======================         |
     559.951     1380     685.4       60    SwPowerCap   |======================          |
     610.725     1380     685.4       60    SwPowerCap   |======================          |
     661.568     1335     744.0       59    SwPowerCap   |======================          |
     712.370     1335     744.0       59    SwPowerCap   |======================          |
     763.240     1342     825.9       60    SwPowerCap   |======================          |
     814.120     1342     825.9       60    SwPowerCap   |======================          |
     865.023     1350     885.9       60    SwPowerCap   |======================          |
     915.882     1350     885.9       60    SwPowerCap   |======================          |
     966.740     1350     971.5       60    SwPowerCap   |======================          |
    1017.618     1350     971.5       60    SwPowerCap   |======================          |
    1068.526     1357    1011.9       60    SwPowerCap   |======================          |
    1119.511     1357    1011.9       60    SwPowerCap   |======================          |
    1170.374     1350    1007.3       61    SwPowerCap   |======================          |
    1221.239     1350    1007.3       61    SwPowerCap   |======================          |
    1272.114     1350    1002.5       61    SwPowerCap   |======================          |
    1322.994     1350    1002.5       61    SwPowerCap   |======================          |
    1373.889     1342     997.8       61    SwPowerCap   |======================          |
    1424.737     1342     997.8       61    SwPowerCap   |======================          |
    1475.591     1350     992.4       61    SwPowerCap   |======================          |
    1526.390     1350     992.4       61    SwPowerCap   |======================          |
    1577.181     1350     990.0       61    SwPowerCap   |======================          |
    1627.952     1350     990.0       61    SwPowerCap   |======================          |
    1678.761     1342     992.4       61    SwPowerCap   |======================          |
    1729.562     1342     992.4       61    SwPowerCap   |======================          |
    1780.433     1350     993.3       61    SwPowerCap   |======================          |
    1831.314     1350     993.3       61    SwPowerCap   |======================          |
    1882.190     1365     995.3       61    SwPowerCap   |======================          |
    1933.072     1365     995.3       61    SwPowerCap   |======================          |
    1983.946     1342     994.6       61    SwPowerCap   |======================          |
    2034.813     1342     994.6       61    SwPowerCap   |======================          |
    2085.676     1342     994.5       61    SwPowerCap   |======================          |
    2136.572     1342     994.5       61    SwPowerCap   |======================          |
    2187.443     1350     993.3       61    SwPowerCap   |======================          |
    2238.311     1350     993.3       61    SwPowerCap   |======================          |
    2289.178     1350     993.3       61    SwPowerCap   |======================          |
    2340.065     1350     993.3       61    SwPowerCap   |======================          |
    2391.002     1350     993.1       61    SwPowerCap   |======================          |
    2441.891     1350     993.1       61    SwPowerCap   |======================          |
    2492.703     1342     993.2       62    SwPowerCap   |======================          |
    2543.530     1342     993.2       62    SwPowerCap   |======================          |
    2594.272     1350     993.8       61    SwPowerCap   |======================          |
    2645.060     1350     993.8       61    SwPowerCap   |======================          |
    2695.866     1342     994.1       61    SwPowerCap   |======================          |
    2746.676     1342     994.1       61    SwPowerCap   |======================          |
    2797.511     1350     994.4       61    SwPowerCap   |======================          |
    2848.378     1350     994.4       61    SwPowerCap   |======================          |
    2899.135     1350     995.0       62    SwPowerCap   |======================          |
    2950.073     1350     995.6       62    SwPowerCap   |======================          |
    3000.800     1350     995.6       62    SwPowerCap   |======================          |
    3051.812     1342     996.2       62    SwPowerCap   |======================          |
    3102.557     1342     996.2       62    SwPowerCap   |======================          |
    3153.576     1350     995.6       62    SwPowerCap   |======================          |
    3204.316     1350     995.6       62    SwPowerCap   |======================          |
    3255.313     1350     995.9       62    SwPowerCap   |======================          |
    3306.044     1350     995.9       62    SwPowerCap   |======================          |
    3356.374     1342     995.6       62    SwPowerCap   |======================          |
    3407.113     1342     995.6       62    SwPowerCap   |======================          |
    3458.050     1350     995.3       62    SwPowerCap   |======================          |
    3508.831     1350     995.3       62    SwPowerCap   |======================          |
    3559.665     1350     995.6       62    SwPowerCap   |======================          |
    3610.412     1350     995.6       62    SwPowerCap   |======================          |
    3661.232     1350     996.0       62    SwPowerCap   |======================          |
    3711.987     1350     996.0       62    SwPowerCap   |======================          |
    3762.968     1342     996.0       62    SwPowerCap   |======================          |
Average Runtime: 1525.67 us
Average Throughput: 1441.35 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
Window: 3767.545 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3687 J (avg 978.8 W over window)
SM Clock: avg 1401.1 MHz sd 116.7 MHz min 1320 MHz max 1965 MHz
Power: avg 882.4 W min 240.373 W max 1011.75 W
Temp: avg 44.4 C min 31 C max 46 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.163     1965     240.6       31          none   |================================|
      51.488     1965     240.4       33          none   |================================|
     102.428     1965     240.4       33          none   |================================|
     153.406     1357     335.0       40    SwPowerCap   |======================          |
     204.408     1357     335.0       40    SwPowerCap   |======================          |
     255.328     1372     393.6       42    SwPowerCap   |======================          |
     306.271     1372     393.6       42    SwPowerCap   |======================          |
     357.161     1417     489.8       43    SwPowerCap   |=======================         |
     411.196     1417     559.7       44    SwPowerCap   |=======================         |
     461.979     1417     559.7       44    SwPowerCap   |=======================         |
     512.761     1320     630.5       44    SwPowerCap   |=====================           |
     563.501     1320     630.5       44    SwPowerCap   |=====================           |
     614.308     1357     716.0       44    SwPowerCap   |======================          |
     665.194     1357     716.0       44    SwPowerCap   |======================          |
     715.956     1372     788.7       44    SwPowerCap   |======================          |
     766.845     1372     788.7       44    SwPowerCap   |======================          |
     817.616     1357     859.3       45    SwPowerCap   |======================          |
     868.480     1357     859.3       45    SwPowerCap   |======================          |
     919.293     1380     936.3       45    SwPowerCap   |======================          |
     970.194     1380     936.3       45    SwPowerCap   |======================          |
    1021.051     1380    1011.7       45    SwPowerCap   |======================          |
    1071.879     1380    1011.7       45    SwPowerCap   |======================          |
    1122.794     1380     997.7       45    SwPowerCap   |======================          |
    1173.719     1380     997.7       45    SwPowerCap   |======================          |
    1224.595     1380     996.7       45    SwPowerCap   |======================          |
    1275.456     1380     996.7       45    SwPowerCap   |======================          |
    1326.398     1380     991.5       45    SwPowerCap   |======================          |
    1377.179     1380     991.5       45    SwPowerCap   |======================          |
    1428.048     1380     986.4       45    SwPowerCap   |======================          |
    1478.813     1380     986.4       45    SwPowerCap   |======================          |
    1529.684     1380     989.4       45    SwPowerCap   |======================          |
    1580.503     1380     989.4       45    SwPowerCap   |======================          |
    1631.320     1380     989.6       45    SwPowerCap   |======================          |
    1682.208     1380     989.6       45    SwPowerCap   |======================          |
    1732.925     1380     992.0       45    SwPowerCap   |======================          |
    1783.807     1380     992.0       45    SwPowerCap   |======================          |
    1834.655     1380     994.3       45    SwPowerCap   |======================          |
    1885.497     1380     994.3       45    SwPowerCap   |======================          |
    1936.371     1380     992.8       45    SwPowerCap   |======================          |
    1987.251     1380     992.8       45    SwPowerCap   |======================          |
    2038.134     1380     992.7       45    SwPowerCap   |======================          |
    2088.987     1380     992.7       45    SwPowerCap   |======================          |
    2139.856     1380     992.3       45    SwPowerCap   |======================          |
    2190.728     1380     992.3       45    SwPowerCap   |======================          |
    2241.575     1380     993.0       45    SwPowerCap   |======================          |
    2292.461     1380     993.0       45    SwPowerCap   |======================          |
    2343.285     1380     993.7       45    SwPowerCap   |======================          |
    2394.341     1380     993.7       45    SwPowerCap   |======================          |
    2445.246     1380     993.5       45    SwPowerCap   |======================          |
    2495.936     1380     993.5       45    SwPowerCap   |======================          |
    2546.728     1380     993.2       45    SwPowerCap   |======================          |
    2597.475     1380     993.2       45    SwPowerCap   |======================          |
    2648.238     1380     993.3       45    SwPowerCap   |======================          |
    2699.041     1380     993.3       45    SwPowerCap   |======================          |
    2749.742     1380     993.6       45    SwPowerCap   |======================          |
    2800.541     1380     993.6       45    SwPowerCap   |======================          |
    2851.313     1380     993.6       46    SwPowerCap   |======================          |
    2902.103     1380     993.6       46    SwPowerCap   |======================          |
    2952.920     1380     993.6       46    SwPowerCap   |======================          |
    3003.758     1380     993.6       46    SwPowerCap   |======================          |
    3054.581     1372     993.1       45    SwPowerCap   |======================          |
    3105.422     1372     993.1       45    SwPowerCap   |======================          |
    3156.236     1380     993.2       46    SwPowerCap   |======================          |
    3207.188     1380     993.2       46    SwPowerCap   |======================          |
    3258.035     1380     992.9       46    SwPowerCap   |======================          |
    3309.046     1380     992.9       46    SwPowerCap   |======================          |
    3359.921     1380     992.8       46    SwPowerCap   |======================          |
    3410.896     1380     992.8       46    SwPowerCap   |======================          |
    3461.750     1380     992.5       46    SwPowerCap   |======================          |
    3512.539     1380     992.5       46    SwPowerCap   |======================          |
    3563.388     1380     992.5       46    SwPowerCap   |======================          |
    3614.175     1380     992.6       46    SwPowerCap   |======================          |
    3664.991     1380     992.6       46    SwPowerCap   |======================          |
    3716.887     1380     992.5       46    SwPowerCap   |======================          |
Average Runtime: 1500.35 us
Average Throughput: 1465.67 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 72 / 76, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 72: algo 66, tile 210, stages 35, cluster shape 9, split-k 1
cuBLASLt M 8192 SMs 76: algo 66, tile 210, stages 35, cluster shape 9, split-k 1
Window: 4172.746 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4122 J (avg 988.0 W over window)
SM Clock: avg 1353.8 MHz sd 131.8 MHz min 1237 MHz max 1965 MHz
Power: avg 890.3 W min 251.335 W max 1001.26 W
Temp: avg 50.3 C min 37 C max 53 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.188     1965     251.3       37          none   |================================|
      51.694     1965     251.3       37          none   |================================|
     102.419     1830     323.4       45          none   |==============================  |
     153.283     1830     323.4       45          none   |==============================  |
     204.019     1372     402.3       47    SwPowerCap   |======================          |
     254.969     1372     402.3       47    SwPowerCap   |======================          |
     305.704     1342     476.3       47    SwPowerCap   |======================          |
     356.762     1342     476.3       47    SwPowerCap   |======================          |
     407.529     1395     544.4       49    SwPowerCap   |=======================         |
     458.620     1395     544.4       49    SwPowerCap   |=======================         |
     509.329     1275     633.3       49    SwPowerCap   |=====================           |
     560.285     1275     633.3       49    SwPowerCap   |=====================           |
     611.019     1342     694.4       48    SwPowerCap   |======================          |
     661.941     1342     694.4       48    SwPowerCap   |======================          |
     712.672     1297     772.3       49    SwPowerCap   |=====================           |
     763.590     1297     772.3       49    SwPowerCap   |=====================           |
     814.279     1387     849.9       50    SwPowerCap   |=======================         |
     865.278     1387     849.9       50    SwPowerCap   |=======================         |
     916.012     1365     920.2       50    SwPowerCap   |======================          |
     966.825     1365     920.2       50    SwPowerCap   |======================          |
    1017.594     1357     993.6       50    SwPowerCap   |======================          |
    1068.613     1357     993.6       50    SwPowerCap   |======================          |
    1119.347     1357    1001.3       50    SwPowerCap   |======================          |
    1170.383     1357    1001.3       50    SwPowerCap   |======================          |
    1221.094     1335     997.5       50    SwPowerCap   |======================          |
    1272.064     1335     997.5       50    SwPowerCap   |======================          |
    1322.883     1342     990.4       51    SwPowerCap   |======================          |
    1373.855     1342     990.4       51    SwPowerCap   |======================          |
    1424.706     1275     984.2       50    SwPowerCap   |=====================           |
    1475.732     1275     984.2       50    SwPowerCap   |=====================           |
    1526.682     1357     977.1       51    SwPowerCap   |======================          |
    1577.673     1297     977.1       51    SwPowerCap   |=====================           |
    1628.429     1297     981.2       51    SwPowerCap   |=====================           |
    1679.363     1395     981.2       51    SwPowerCap   |=======================         |
    1730.107     1395     990.5       52    SwPowerCap   |=======================         |
    1781.056     1275     988.3       51    SwPowerCap   |=====================           |
    1831.793     1275     988.3       51    SwPowerCap   |=====================           |
    1882.888     1275     985.7       51    SwPowerCap   |=====================           |
    1933.587     1275     985.7       51    SwPowerCap   |=====================           |
    1984.605     1275     989.7       52    SwPowerCap   |=====================           |
    2035.382     1275     989.7       52    SwPowerCap   |=====================           |
    2086.430     1372     987.4       51    SwPowerCap   |======================          |
    2137.197     1372     987.4       51    SwPowerCap   |======================          |
    2188.225     1275     985.2       51    SwPowerCap   |=====================           |
    2239.031     1275     985.2       51    SwPowerCap   |=====================           |
    2290.031     1275     985.8       51    SwPowerCap   |=====================           |
    2340.797     1275     985.8       51    SwPowerCap   |=====================           |
    2391.791     1305     986.4       51    SwPowerCap   |=====================           |
    2441.856     1305     986.4       51    SwPowerCap   |=====================           |
    2492.822     1290     986.6       51    SwPowerCap   |=====================           |
    2543.582     1290     986.6       51    SwPowerCap   |=====================           |
    2594.467     1305     985.1       51    SwPowerCap   |=====================           |
    2645.176     1305     985.1       51    SwPowerCap   |=====================           |
    2696.224     1387     986.4       52    SwPowerCap   |=======================         |
    2748.994     1387     986.4       52    SwPowerCap   |=======================         |
    2800.047     1335     986.4       51    SwPowerCap   |======================          |
    2850.816     1335     986.4       51    SwPowerCap   |======================          |
    2901.880     1350     983.7       52    SwPowerCap   |======================          |
    2952.605     1350     983.7       52    SwPowerCap   |======================          |
    3003.611     1440     989.7       53    SwPowerCap   |=======================         |
    3054.363     1440     989.7       53    SwPowerCap   |=======================         |
    3105.408     1237     989.8       51    SwPowerCap   |====================            |
    3156.158     1237     989.8       51    SwPowerCap   |====================            |
    3207.178     1305     987.9       52    SwPowerCap   |=====================           |
    3257.950     1305     987.9       52    SwPowerCap   |=====================           |
    3308.981     1305     988.3       52    SwPowerCap   |=====================           |
    3359.737     1305     988.3       52    SwPowerCap   |=====================           |
    3410.729     1312     990.3       51    SwPowerCap   |=====================           |
    3461.612     1312     990.3       51    SwPowerCap   |=====================           |
    3512.060     1350     992.7       52    SwPowerCap   |======================          |
    3562.827     1350     992.7       52    SwPowerCap   |======================          |
    3613.730     1372     991.8       51    SwPowerCap   |======================          |
    3664.478     1372     991.8       51    SwPowerCap   |======================          |
    3715.482     1237     991.2       52    SwPowerCap   |====================            |
    3766.236     1237     991.2       52    SwPowerCap   |====================            |
    3817.229     1312     988.1       52    SwPowerCap   |=====================           |
    3868.015     1312     988.1       52    SwPowerCap   |=====================           |
    3918.987     1335     991.6       52    SwPowerCap   |======================          |
    3969.730     1335     991.6       52    SwPowerCap   |======================          |
    4020.604     1305     981.5       52    SwPowerCap   |=====================           |
    4071.354     1305     981.5       52    SwPowerCap   |=====================           |
    4122.221     1342     988.2       52    SwPowerCap   |======================          |
Average Runtime: 1664.22 us
Average Throughput: 1321.36 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
Window: 3771.547 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3739 J (avg 991.5 W over window)
SM Clock: avg 1385.3 MHz sd 100.8 MHz min 1327 MHz max 1965 MHz
Power: avg 880.2 W min 256.942 W max 1008.88 W
Temp: avg 56.5 C min 43 C max 58 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.157     1965     256.9       44          none   |================================|
      55.490     1965     256.9       44          none   |================================|
     106.189     1515     314.9       43    SwPowerCap   |=========================       |
     157.186     1515     314.9       43    SwPowerCap   |=========================       |
     207.934     1387     397.1       52    SwPowerCap   |=======================         |
     258.916     1387     397.1       52    SwPowerCap   |=======================         |
     309.631     1395     473.6       54    SwPowerCap   |=======================         |
     360.547     1395     473.6       54    SwPowerCap   |=======================         |
     411.231     1410     538.4       55    SwPowerCap   |=======================         |
     462.169     1410     538.4       55    SwPowerCap   |=======================         |
     512.905     1395     628.2       56    SwPowerCap   |=======================         |
     563.078     1395     628.2       56    SwPowerCap   |=======================         |
     613.895     1327     699.0       56    SwPowerCap   |======================          |
     663.976     1327     699.0       56    SwPowerCap   |======================          |
     714.803     1357     769.0       56    SwPowerCap   |======================          |
     765.860     1357     769.0       56    SwPowerCap   |======================          |
     816.692     1357     831.9       56    SwPowerCap   |======================          |
     867.728     1357     831.9       56    SwPowerCap   |======================          |
     918.558     1357     916.4       57    SwPowerCap   |======================          |
     969.595     1357     916.4       57    SwPowerCap   |======================          |
    1020.445     1380     989.3       57    SwPowerCap   |======================          |
    1070.514     1380     989.3       57    SwPowerCap   |======================          |
    1121.375     1357    1008.9       57    SwPowerCap   |======================          |
    1172.468     1357    1008.9       57    SwPowerCap   |======================          |
    1223.288     1357    1003.0       57    SwPowerCap   |======================          |
    1274.368     1357    1003.0       57    SwPowerCap   |======================          |
    1325.191     1357     997.3       57    SwPowerCap   |======================          |
    1376.143     1380     997.3       57    SwPowerCap   |======================          |
    1426.926     1380     991.4       57    SwPowerCap   |======================          |
    1477.953     1357     987.2       57    SwPowerCap   |======================          |
    1529.771     1357     987.2       57    SwPowerCap   |======================          |
    1579.937     1380     988.3       58    SwPowerCap   |======================          |
    1630.654     1380     988.3       58    SwPowerCap   |======================          |
    1681.633     1357     989.5       58    SwPowerCap   |======================          |
    1732.424     1357     989.5       58    SwPowerCap   |======================          |
    1783.268     1357     990.0       58    SwPowerCap   |======================          |
    1834.134     1357     990.0       58    SwPowerCap   |======================          |
    1885.002     1380     990.2       58    SwPowerCap   |======================          |
    1935.995     1380     990.2       58    SwPowerCap   |======================          |
    1986.884     1357     989.7       58    SwPowerCap   |======================          |
    2040.884     1357     989.7       58    SwPowerCap   |======================          |
    2091.796     1357     987.8       58    SwPowerCap   |======================          |
    2142.669     1357     987.8       58    SwPowerCap   |======================          |
    2193.582     1357     987.5       58    SwPowerCap   |======================          |
    2245.461     1357     987.5       58    SwPowerCap   |======================          |
    2296.284     1365     988.8       58    SwPowerCap   |======================          |
    2346.985     1365     988.8       58    SwPowerCap   |======================          |
    2397.819     1357     989.2       58    SwPowerCap   |======================          |
    2448.596     1357     989.2       58    SwPowerCap   |======================          |
    2499.452     1357     989.0       58    SwPowerCap   |======================          |
    2550.264     1357     989.0       58    SwPowerCap   |======================          |
    2601.115     1357     988.4       58    SwPowerCap   |======================          |
    2651.915     1357     988.4       58    SwPowerCap   |======================          |
    2702.732     1372     988.0       58    SwPowerCap   |======================          |
    2753.587     1372     988.0       58    SwPowerCap   |======================          |
    2804.383     1357     988.3       58    SwPowerCap   |======================          |
    2855.265     1357     988.3       58    SwPowerCap   |======================          |
    2905.929     1380     987.9       58    SwPowerCap   |======================          |
    2956.806     1380     987.9       58    SwPowerCap   |======================          |
    3007.465     1372     988.8       58    SwPowerCap   |======================          |
    3058.402     1372     988.8       58    SwPowerCap   |======================          |
    3109.094     1357     989.3       58    SwPowerCap   |======================          |
    3160.108     1357     989.3       58    SwPowerCap   |======================          |
    3210.796     1357     989.5       58    SwPowerCap   |======================          |
    3262.827     1357     989.5       58    SwPowerCap   |======================          |
    3313.556     1357     988.6       58    SwPowerCap   |======================          |
    3364.453     1357     988.6       58    SwPowerCap   |======================          |
    3415.203     1357     989.0       58    SwPowerCap   |======================          |
    3466.174     1357     989.0       58    SwPowerCap   |======================          |
    3516.877     1357     989.0       58    SwPowerCap   |======================          |
    3568.025     1357     989.0       58    SwPowerCap   |======================          |
    3618.782     1357     989.7       58    SwPowerCap   |======================          |
    3669.807     1357     989.7       58    SwPowerCap   |======================          |
    3720.549     1357     990.0       58    SwPowerCap   |======================          |
Average Runtime: 1508.46 us
Average Throughput: 1457.79 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
Window: 3832.100 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3759 J (avg 981.0 W over window)
SM Clock: avg 1372.5 MHz sd 122.8 MHz min 1305 MHz max 1965 MHz
Power: avg 882.9 W min 245.342 W max 1016.41 W
Temp: avg 50.9 C min 36 C max 53 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.275     1965     245.3       36          none   |================================|
      51.913     1965     262.4       36          none   |================================|
     102.927     1965     262.4       36          none   |================================|
     153.721     1365     347.4       45    SwPowerCap   |======================          |
     204.705     1365     347.4       45    SwPowerCap   |======================          |
     255.486     1410     427.9       47    SwPowerCap   |=======================         |
     306.401     1410     427.9       47    SwPowerCap   |=======================         |
     357.163     1372     506.7       48    SwPowerCap   |======================          |
     408.125     1372     506.7       48    SwPowerCap   |======================          |
     458.679     1402     587.1       49    SwPowerCap   |=======================         |
     509.625     1402     587.1       49    SwPowerCap   |=======================         |
     560.292     1327     660.6       50    SwPowerCap   |======================          |
     611.266     1327     660.6       50    SwPowerCap   |======================          |
     661.962     1342     721.3       49    SwPowerCap   |======================          |
     712.975     1342     721.3       49    SwPowerCap   |======================          |
     763.690     1350     806.3       50    SwPowerCap   |======================          |
     814.638     1350     806.3       50    SwPowerCap   |======================          |
     865.611     1312     882.7       51    SwPowerCap   |=====================           |
     916.478     1312     882.7       51    SwPowerCap   |=====================           |
     967.131     1365     955.7       51    SwPowerCap   |======================          |
    1017.988     1365     955.7       51    SwPowerCap   |======================          |
    1068.655     1305    1016.4       51    SwPowerCap   |=====================           |
    1119.447     1305    1016.4       51    SwPowerCap   |=====================           |
    1170.192     1327    1003.3       51    SwPowerCap   |======================          |
    1220.989     1327    1003.3       51    SwPowerCap   |======================          |
    1271.799     1327     999.2       52    SwPowerCap   |======================          |
    1322.901     1327     999.2       52    SwPowerCap   |======================          |
    1373.634     1357     994.6       52    SwPowerCap   |======================          |
    1424.392     1357     994.6       52    SwPowerCap   |======================          |
    1475.121     1342     990.3       52    SwPowerCap   |======================          |
    1525.935     1342     990.3       52    SwPowerCap   |======================          |
    1576.698     1357     986.9       52    SwPowerCap   |======================          |
    1627.507     1357     986.9       52    SwPowerCap   |======================          |
    1678.271     1320     991.4       52    SwPowerCap   |=====================           |
    1728.990     1320     991.4       52    SwPowerCap   |=====================           |
    1779.778     1320     992.7       52    SwPowerCap   |=====================           |
    1830.575     1320     992.7       52    SwPowerCap   |=====================           |
    1881.320     1357     990.5       52    SwPowerCap   |======================          |
    1932.099     1357     990.5       52    SwPowerCap   |======================          |
    1989.955     1357     991.0       52    SwPowerCap   |======================          |
    2044.840     1357     991.5       52    SwPowerCap   |======================          |
    2095.604     1357     991.5       52    SwPowerCap   |======================          |
    2146.437     1335     990.9       52    SwPowerCap   |======================          |
    2197.234     1335     990.9       52    SwPowerCap   |======================          |
    2248.067     1357     991.7       52    SwPowerCap   |======================          |
    2298.180     1357     991.7       52    SwPowerCap   |======================          |
    2348.985     1357     989.6       52    SwPowerCap   |======================          |
    2399.821     1357     989.6       52    SwPowerCap   |======================          |
    2450.631     1335     991.2       53    SwPowerCap   |======================          |
    2501.450     1335     991.2       53    SwPowerCap   |======================          |
    2552.247     1342     993.5       53    SwPowerCap   |======================          |
    2603.055     1342     993.5       53    SwPowerCap   |======================          |
    2653.845     1327     993.4       53    SwPowerCap   |======================          |
    2704.640     1327     993.4       53    SwPowerCap   |======================          |
    2755.406     1357     992.0       53    SwPowerCap   |======================          |
    2806.446     1357     992.0       53    SwPowerCap   |======================          |
    2857.085     1357     992.3       53    SwPowerCap   |======================          |
    2907.941     1357     992.3       53    SwPowerCap   |======================          |
    2958.606     1350     993.1       53    SwPowerCap   |======================          |
    3009.451     1350     993.1       53    SwPowerCap   |======================          |
    3060.117     1342     992.9       53    SwPowerCap   |======================          |
    3110.918     1342     992.9       53    SwPowerCap   |======================          |
    3161.569     1365     993.2       53    SwPowerCap   |======================          |
    3212.449     1365     993.2       53    SwPowerCap   |======================          |
    3263.140     1342     992.2       53    SwPowerCap   |======================          |
    3314.064     1342     992.2       53    SwPowerCap   |======================          |
    3364.715     1365     993.7       53    SwPowerCap   |======================          |
    3415.688     1365     993.7       53    SwPowerCap   |======================          |
    3466.319     1342     993.8       53    SwPowerCap   |======================          |
    3517.266     1342     993.8       53    SwPowerCap   |======================          |
    3570.050     1327     992.3       53    SwPowerCap   |======================          |
    3621.126     1327     992.3       53    SwPowerCap   |======================          |
    3672.016     1357     992.3       53    SwPowerCap   |======================          |
    3722.159     1357     992.3       53    SwPowerCap   |======================          |
    3772.880     1342     991.8       53    SwPowerCap   |======================          |
Average Runtime: 1526.04 us
Average Throughput: 1441 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 3997.326 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3889 J (avg 973.1 W over window)
SM Clock: avg 1487.2 MHz sd 103.3 MHz min 1395 MHz max 1965 MHz
Power: avg 876.8 W min 253.485 W max 1000.11 W
Temp: avg 54.2 C min 40 C max 57 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.337     1965     253.5       40          none   |================================|
      51.821     1965     264.4       40          none   |================================|
     102.005     1965     264.4       40          none   |================================|
     152.275     1575     372.7       48    SwPowerCap   |==========================      |
     202.683     1575     372.7       48    SwPowerCap   |==========================      |
     252.978     1402     431.7       50    SwPowerCap   |=======================         |
     303.392     1402     431.7       50    SwPowerCap   |=======================         |
     356.064     1545     503.3       51    SwPowerCap   |=========================       |
     406.613     1545     503.3       51    SwPowerCap   |=========================       |
     457.323     1447     592.1       52    SwPowerCap   |========================        |
     507.974     1447     592.1       52    SwPowerCap   |========================        |
     558.409     1447     665.7       52    SwPowerCap   |========================        |
     608.980     1447     665.7       52    SwPowerCap   |========================        |
     659.609     1395     724.5       53    SwPowerCap   |=======================         |
     710.033     1395     724.5       53    SwPowerCap   |=======================         |
     760.606     1447     795.1       53    SwPowerCap   |========================        |
     811.132     1447     795.1       53    SwPowerCap   |========================        |
     861.539     1447     883.0       54    SwPowerCap   |========================        |
     912.117     1447     883.0       54    SwPowerCap   |========================        |
     962.533     1492     955.4       54    SwPowerCap   |========================        |
    1013.089     1492     955.4       54    SwPowerCap   |========================        |
    1063.677     1492    1000.1       54    SwPowerCap   |========================        |
    1114.574     1492    1000.1       54    SwPowerCap   |========================        |
    1165.590     1515     978.4       54    SwPowerCap   |=========================       |
    1216.714     1515     978.4       54    SwPowerCap   |=========================       |
    1267.326     1402     978.6       55    SwPowerCap   |=======================         |
    1317.698     1402     978.6       55    SwPowerCap   |=======================         |
    1368.223     1485     972.0       54    SwPowerCap   |========================        |
    1418.632     1485     972.0       54    SwPowerCap   |========================        |
    1469.342     1500     974.6       56    SwPowerCap   |========================        |
    1519.817     1500     974.6       56    SwPowerCap   |========================        |
    1570.460     1500     977.4       56    SwPowerCap   |========================        |
    1621.246     1500     977.4       56    SwPowerCap   |========================        |
    1671.785     1470     975.2       55    SwPowerCap   |========================        |
    1722.445     1470     975.2       55    SwPowerCap   |========================        |
    1772.936     1470     977.5       55    SwPowerCap   |========================        |
    1823.430     1470     977.5       55    SwPowerCap   |========================        |
    1873.618     1470     971.4       55    SwPowerCap   |========================        |
    1924.210     1470     971.4       55    SwPowerCap   |========================        |
    1974.813     1500     970.9       55    SwPowerCap   |========================        |
    2025.532     1500     970.9       55    SwPowerCap   |========================        |
    2075.933     1417     972.0       55    SwPowerCap   |=======================         |
    2126.637     1417     972.0       55    SwPowerCap   |=======================         |
    2177.041     1410     972.7       56    SwPowerCap   |=======================         |
    2227.490     1410     972.7       56    SwPowerCap   |=======================         |
    2277.984     1492     969.4       55    SwPowerCap   |========================        |
    2328.457     1492     969.4       55    SwPowerCap   |========================        |
    2379.036     1470     980.9       56    SwPowerCap   |========================        |
    2429.613     1470     980.9       56    SwPowerCap   |========================        |
    2480.189     1462     971.6       55    SwPowerCap   |========================        |
    2530.965     1462     971.6       55    SwPowerCap   |========================        |
    2581.485     1492     974.4       57    SwPowerCap   |========================        |
    2631.833     1492     974.4       57    SwPowerCap   |========================        |
    2682.474     1500     971.5       56    SwPowerCap   |========================        |
    2732.848     1447     971.5       56    SwPowerCap   |========================        |
    2783.420     1447     976.8       57    SwPowerCap   |========================        |
    2834.323     1447     976.8       57    SwPowerCap   |========================        |
    2884.647     1447     978.0       56    SwPowerCap   |========================        |
    2935.156     1440     971.0       56    SwPowerCap   |=======================         |
    2985.561     1440     971.0       56    SwPowerCap   |=======================         |
    3036.158     1477     977.8       56    SwPowerCap   |========================        |
    3087.054     1477     977.8       56    SwPowerCap   |========================        |
    3137.795     1515     980.7       57    SwPowerCap   |=========================       |
    3188.332     1515     980.7       57    SwPowerCap   |=========================       |
    3238.730     1425     983.3       56    SwPowerCap   |=======================         |
    3289.177     1425     983.3       56    SwPowerCap   |=======================         |
    3339.856     1455     972.3       56    SwPowerCap   |========================        |
    3390.242     1455     972.3       56    SwPowerCap   |========================        |
    3440.745     1440     981.9       56    SwPowerCap   |=======================         |
    3491.199     1440     981.9       56    SwPowerCap   |=======================         |
    3541.650     1470     975.3       56    SwPowerCap   |========================        |
    3592.297     1470     975.3       56    SwPowerCap   |========================        |
    3642.914     1567     978.4       56    SwPowerCap   |==========================      |
    3693.532     1567     978.4       56    SwPowerCap   |==========================      |
    3744.079     1462     975.6       57    SwPowerCap   |========================        |
    3794.344     1462     975.6       57    SwPowerCap   |========================        |
    3845.150     1432     980.5       56    SwPowerCap   |=======================         |
    3895.524     1432     980.5       56    SwPowerCap   |=======================         |
    3946.465     1455     977.5       56    SwPowerCap   |========================        |
Average Runtime: 1591.07 us
Average Throughput: 1382.1 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 513, stages 35, cluster shape 6, split-k 1
Window: 4017.997 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3901 J (avg 971.1 W over window)
SM Clock: avg 1483.4 MHz sd 105.6 MHz min 1252 MHz max 1965 MHz
Power: avg 881.6 W min 253.324 W max 1011.27 W
Temp: avg 54.5 C min 41 C max 57 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.192     1965     253.6       41          none   |================================|
      51.300     1965     253.3       41          none   |================================|
     102.162     1575     253.3       41          none   |==========================      |
     153.140     1575     339.8       49    SwPowerCap   |==========================      |
     204.054     1462     339.8       49    SwPowerCap   |========================        |
     254.914     1462     415.1       51    SwPowerCap   |========================        |
     305.791     1507     494.4       52    SwPowerCap   |=========================       |
     356.683     1507     494.4       52    SwPowerCap   |=========================       |
     407.586     1552     570.2       53    SwPowerCap   |=========================       |
     458.393     1552     570.2       53    SwPowerCap   |=========================       |
     509.315     1252     637.9       54    SwPowerCap   |====================            |
     560.155     1252     637.9       54    SwPowerCap   |====================            |
     611.004     1440     711.4       53    SwPowerCap   |=======================         |
     661.945     1440     711.4       53    SwPowerCap   |=======================         |
     712.733     1522     790.4       54    SwPowerCap   |=========================       |
     763.650     1522     790.4       54    SwPowerCap   |=========================       |
     814.531     1455     850.9       55    SwPowerCap   |========================        |
     865.400     1455     850.9       55    SwPowerCap   |========================        |
     916.306     1537     935.0       55    SwPowerCap   |=========================       |
     967.042     1537     935.0       55    SwPowerCap   |=========================       |
    1018.056     1425    1011.3       56    SwPowerCap   |=======================         |
    1068.789     1425    1011.3       56    SwPowerCap   |=======================         |
    1119.807     1372    1001.7       55    SwPowerCap   |======================          |
    1170.533     1372    1001.7       55    SwPowerCap   |======================          |
    1221.594     1470     994.2       55    SwPowerCap   |========================        |
    1272.368     1470     994.2       55    SwPowerCap   |========================        |
    1323.376     1372     983.1       55    SwPowerCap   |======================          |
    1374.150     1372     983.1       55    SwPowerCap   |======================          |
    1425.081     1380     982.3       55    SwPowerCap   |======================          |
    1475.853     1380     982.3       55    SwPowerCap   |======================          |
    1526.795     1500     976.8       55    SwPowerCap   |========================        |
    1577.531     1500     976.8       55    SwPowerCap   |========================        |
    1628.528     1455     987.3       56    SwPowerCap   |========================        |
    1679.480     1455     987.3       56    SwPowerCap   |========================        |
    1730.391     1522     983.8       55    SwPowerCap   |=========================       |
    1781.165     1522     983.8       55    SwPowerCap   |=========================       |
    1832.151     1372     985.4       55    SwPowerCap   |======================          |
    1882.916     1372     985.4       55    SwPowerCap   |======================          |
    1933.934     1552     983.0       55    SwPowerCap   |=========================       |
    1984.722     1552     983.0       55    SwPowerCap   |=========================       |
    2035.800     1470     985.1       56    SwPowerCap   |========================        |
    2086.588     1470     985.1       56    SwPowerCap   |========================        |
    2136.624     1417     985.7       55    SwPowerCap   |=======================         |
    2187.384     1417     985.7       55    SwPowerCap   |=======================         |
    2237.442     1485     985.7       55    SwPowerCap   |========================        |
    2288.184     1485     985.7       55    SwPowerCap   |========================        |
    2339.188     1432     991.8       56    SwPowerCap   |=======================         |
    2389.958     1432     991.8       56    SwPowerCap   |=======================         |
    2440.898     1372     988.4       55    SwPowerCap   |======================          |
    2491.655     1372     988.4       55    SwPowerCap   |======================          |
    2542.665     1485     988.2       55    SwPowerCap   |========================        |
    2593.432     1485     988.2       55    SwPowerCap   |========================        |
    2644.449     1492     987.8       56    SwPowerCap   |========================        |
    2695.414     1492     987.8       56    SwPowerCap   |========================        |
    2746.327     1507     985.1       56    SwPowerCap   |=========================       |
    2797.099     1507     985.1       56    SwPowerCap   |=========================       |
    2848.085     1515     981.1       56    SwPowerCap   |=========================       |
    2898.839     1515     981.1       56    SwPowerCap   |=========================       |
    2949.902     1500     980.7       55    SwPowerCap   |========================        |
    3000.655     1500     980.7       55    SwPowerCap   |========================        |
    3051.715     1507     978.4       57    SwPowerCap   |=========================       |
    3102.495     1507     978.4       57    SwPowerCap   |=========================       |
    3153.538     1470     981.5       56    SwPowerCap   |========================        |
    3204.298     1305     981.5       56    SwPowerCap   |=====================           |
    3255.354     1305     965.5       55    SwPowerCap   |=====================           |
    3306.120     1560     965.5       55    SwPowerCap   |=========================       |
    3357.123     1560     947.9       54    SwPowerCap   |=========================       |
    3407.940     1590     952.1       55    SwPowerCap   |==========================      |
    3458.923     1590     952.1       55    SwPowerCap   |==========================      |
    3509.662     1485     956.7       56    SwPowerCap   |========================        |
    3560.679     1485     956.7       56    SwPowerCap   |========================        |
    3611.437     1515     957.0       56    SwPowerCap   |=========================       |
    3662.491     1515     957.0       56    SwPowerCap   |=========================       |
    3713.278     1507     960.5       57    SwPowerCap   |=========================       |
    3764.162     1507     960.5       57    SwPowerCap   |=========================       |
    3814.911     1522     961.6       56    SwPowerCap   |=========================       |
    3865.844     1522     961.6       56    SwPowerCap   |=========================       |
    3916.610     1507     971.6       57    SwPowerCap   |=========================       |
    3967.678     1507     971.6       57    SwPowerCap   |=========================       |
Average Runtime: 1598.32 us
Average Throughput: 1375.84 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 513, stages 35, cluster shape 3, split-k 1
Window: 3870.734 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3826 J (avg 988.6 W over window)
SM Clock: avg 1360.3 MHz sd 126.2 MHz min 1237 MHz max 1965 MHz
Power: avg 884.8 W min 256.308 W max 1005.07 W
Temp: avg 51.4 C min 37 C max 54 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.211     1965     256.5       37          none   |================================|
      51.938     1965     256.3       42          none   |================================|
     102.752     1965     256.3       42          none   |================================|
     153.673     1312     341.5       42          none   |=====================           |
     204.533     1312     341.5       42          none   |=====================           |
     255.494     1395     418.6       48    SwPowerCap   |=======================         |
     306.392     1395     418.6       48    SwPowerCap   |=======================         |
     357.357     1372     496.2       49    SwPowerCap   |======================          |
     408.245     1372     496.2       49    SwPowerCap   |======================          |
     459.175     1387     578.3       50    SwPowerCap   |=======================         |
     510.116     1387     578.3       50    SwPowerCap   |=======================         |
     561.006     1387     656.4       50    SwPowerCap   |=======================         |
     615.793     1237     656.4       50    SwPowerCap   |====================            |
     666.781     1237     723.7       50    SwPowerCap   |====================            |
     717.726     1275     793.8       50    SwPowerCap   |=====================           |
     768.658     1275     793.8       50    SwPowerCap   |=====================           |
     819.387     1335     867.4       51    SwPowerCap   |======================          |
     870.299     1335     867.4       51    SwPowerCap   |======================          |
     921.039     1305     926.1       51    SwPowerCap   |=====================           |
     971.938     1305     926.1       51    SwPowerCap   |=====================           |
    1022.713     1357    1000.8       52    SwPowerCap   |======================          |
    1073.740     1357    1000.8       52    SwPowerCap   |======================          |
    1124.521     1320    1005.1       52    SwPowerCap   |=====================           |
    1175.578     1320    1005.1       52    SwPowerCap   |=====================           |
    1226.357     1365    1001.3       52    SwPowerCap   |======================          |
    1276.412     1365    1001.3       52    SwPowerCap   |======================          |
    1327.178     1350     995.9       52    SwPowerCap   |======================          |
    1378.234     1350     995.9       52    SwPowerCap   |======================          |
    1428.992     1350     990.8       52    SwPowerCap   |======================          |
    1479.053     1350     990.8       52    SwPowerCap   |======================          |
    1529.815     1357     983.5       52    SwPowerCap   |======================          |
    1580.834     1357     983.5       52    SwPowerCap   |======================          |
    1631.612     1342     987.5       52    SwPowerCap   |======================          |
    1682.635     1342     987.5       52    SwPowerCap   |======================          |
    1733.607     1342     990.9       53    SwPowerCap   |======================          |
    1784.599     1342     990.9       53    SwPowerCap   |======================          |
    1835.358     1357     993.7       52    SwPowerCap   |======================          |
    1886.320     1357     993.7       52    SwPowerCap   |======================          |
    1937.096     1305     992.6       52    SwPowerCap   |=====================           |
    1988.040     1305     992.6       52    SwPowerCap   |=====================           |
    2038.797     1350     991.8       53    SwPowerCap   |======================          |
    2089.729     1350     991.8       53    SwPowerCap   |======================          |
    2140.469     1305     991.6       53    SwPowerCap   |=====================           |
    2191.487     1305     991.6       53    SwPowerCap   |=====================           |
    2242.229     1335     991.9       53    SwPowerCap   |======================          |
    2293.225     1335     991.9       53    SwPowerCap   |======================          |
    2343.961     1335     995.0       53    SwPowerCap   |======================          |
    2394.982     1335     995.0       53    SwPowerCap   |======================          |
    2445.718     1305     994.1       53    SwPowerCap   |=====================           |
    2496.732     1305     994.1       53    SwPowerCap   |=====================           |
    2547.467     1305     993.1       53    SwPowerCap   |=====================           |
    2598.487     1305     993.1       53    SwPowerCap   |=====================           |
    2649.224     1305     994.3       53    SwPowerCap   |=====================           |
    2700.223     1305     994.3       53    SwPowerCap   |=====================           |
    2751.137     1342     992.8       53    SwPowerCap   |======================          |
    2802.070     1342     992.8       53    SwPowerCap   |======================          |
    2852.818     1350     991.3       53    SwPowerCap   |======================          |
    2903.788     1350     991.3       53    SwPowerCap   |======================          |
    2954.548     1342     991.5       53    SwPowerCap   |======================          |
    3005.553     1342     991.5       53    SwPowerCap   |======================          |
    3056.322     1350     993.1       53    SwPowerCap   |======================          |
    3107.303     1350     993.1       53    SwPowerCap   |======================          |
    3158.054     1335     991.9       53    SwPowerCap   |======================          |
    3209.076     1335     991.9       53    SwPowerCap   |======================          |
    3259.912     1342     989.2       53    SwPowerCap   |======================          |
    3310.848     1342     989.2       53    SwPowerCap   |======================          |
    3361.707     1335     990.1       53    SwPowerCap   |======================          |
    3412.653     1335     990.1       53    SwPowerCap   |======================          |
    3463.490     1357     989.2       53    SwPowerCap   |======================          |
    3514.445     1357     989.2       53    SwPowerCap   |======================          |
    3565.364     1342     990.0       53    SwPowerCap   |======================          |
    3616.301     1342     990.0       53    SwPowerCap   |======================          |
    3667.170     1350     990.9       54    SwPowerCap   |======================          |
    3718.232     1305     990.9       54    SwPowerCap   |=====================           |
    3769.013     1305     992.4       53    SwPowerCap   |=====================           |
    3819.905     1342     992.0       53    SwPowerCap   |======================          |
Average Runtime: 1545.41 us
Average Throughput: 1422.94 TFLOP/s
```

</details>

### 8192x16384x4096

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 4025.881 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4024 J (avg 999.7 W over window)
SM Clock: avg 1211.1 MHz sd 125.2 MHz min 1110 MHz max 1965 MHz
Power: avg 894.3 W min 250.208 W max 1009.61 W
Temp: avg 51.2 C min 38 C max 53 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.201     1965     250.2       38          none   |================================|
      52.327     1965     250.2       38          none   |================================|
     103.056     1245     328.3       38          none   |====================            |
     154.120     1245     328.3       38          none   |====================            |
     204.990     1207     404.2       47    SwPowerCap   |====================            |
     255.922     1207     404.2       47    SwPowerCap   |====================            |
     306.847     1245     482.7       49    SwPowerCap   |====================            |
     357.814     1245     482.7       49    SwPowerCap   |====================            |
     408.692     1267     568.1       50    SwPowerCap   |=====================           |
     459.563     1267     568.1       50    SwPowerCap   |=====================           |
     510.440     1110     643.2       51    SwPowerCap   |==================              |
     561.382     1110     643.2       51    SwPowerCap   |==================              |
     612.348     1200     712.6       50    SwPowerCap   |====================            |
     663.283     1200     712.6       50    SwPowerCap   |====================            |
     714.175     1185     786.4       51    SwPowerCap   |===================             |
     765.135     1185     786.4       51    SwPowerCap   |===================             |
     816.059     1252     862.6       51    SwPowerCap   |====================            |
     866.889     1252     862.6       51    SwPowerCap   |====================            |
     917.798     1192     935.2       51    SwPowerCap   |===================             |
     968.593     1192     935.2       51    SwPowerCap   |===================             |
    1019.449     1177    1009.6       52    SwPowerCap   |===================             |
    1070.333     1177    1009.6       52    SwPowerCap   |===================             |
    1121.172     1177    1003.9       52    SwPowerCap   |===================             |
    1172.192     1177    1003.9       52    SwPowerCap   |===================             |
    1223.051     1177    1002.6       52    SwPowerCap   |===================             |
    1273.973     1177    1002.6       52    SwPowerCap   |===================             |
    1324.893     1215     996.3       52    SwPowerCap   |====================            |
    1375.856     1215     996.3       52    SwPowerCap   |====================            |
    1426.757     1177     991.6       52    SwPowerCap   |===================             |
    1477.722     1177     991.6       52    SwPowerCap   |===================             |
    1528.621     1207     989.3       52    SwPowerCap   |====================            |
    1579.525     1207     989.3       52    SwPowerCap   |====================            |
    1630.425     1177     993.4       52    SwPowerCap   |===================             |
    1681.398     1177     993.4       52    SwPowerCap   |===================             |
    1732.303     1192     994.8       52    SwPowerCap   |===================             |
    1783.185     1192     994.8       52    SwPowerCap   |===================             |
    1834.116     1222     993.4       52    SwPowerCap   |====================            |
    1885.005     1222     993.4       52    SwPowerCap   |====================            |
    1936.062     1177     993.3       52    SwPowerCap   |===================             |
    1986.860     1177     993.3       52    SwPowerCap   |===================             |
    2037.712     1177     992.8       52    SwPowerCap   |===================             |
    2088.590     1177     992.8       52    SwPowerCap   |===================             |
    2139.542     1177     993.4       52    SwPowerCap   |===================             |
    2190.421     1177     993.4       52    SwPowerCap   |===================             |
    2241.254     1177     994.0       52    SwPowerCap   |===================             |
    2292.172     1177     994.0       52    SwPowerCap   |===================             |
    2343.061     1177     993.1       52    SwPowerCap   |===================             |
    2394.027     1192     993.1       52    SwPowerCap   |===================             |
    2444.947     1192     992.7       52    SwPowerCap   |===================             |
    2495.838     1177     993.6       53    SwPowerCap   |===================             |
    2546.776     1177     993.6       53    SwPowerCap   |===================             |
    2597.690     1185     993.8       52    SwPowerCap   |===================             |
    2648.596     1185     993.8       52    SwPowerCap   |===================             |
    2699.513     1177     993.2       52    SwPowerCap   |===================             |
    2750.420     1177     993.2       52    SwPowerCap   |===================             |
    2801.405     1177     993.5       52    SwPowerCap   |===================             |
    2852.315     1177     993.5       52    SwPowerCap   |===================             |
    2903.182     1177     993.6       53    SwPowerCap   |===================             |
    2954.120     1177     993.6       53    SwPowerCap   |===================             |
    3004.920     1177     993.7       52    SwPowerCap   |===================             |
    3055.809     1177     993.7       52    SwPowerCap   |===================             |
    3106.633     1177     993.3       53    SwPowerCap   |===================             |
    3157.597     1177     993.3       53    SwPowerCap   |===================             |
    3208.442     1177     993.2       53    SwPowerCap   |===================             |
    3259.323     1177     993.2       53    SwPowerCap   |===================             |
    3310.056     1177     993.8       53    SwPowerCap   |===================             |
    3361.001     1177     993.8       53    SwPowerCap   |===================             |
    3411.798     1275     994.4       53    SwPowerCap   |=====================           |
    3462.732     1275     994.4       53    SwPowerCap   |=====================           |
    3513.559     1177     995.1       53    SwPowerCap   |===================             |
    3564.411     1177     995.1       53    SwPowerCap   |===================             |
    3616.301     1177     994.7       53    SwPowerCap   |===================             |
    3670.235     1177     994.7       53    SwPowerCap   |===================             |
    3721.050     1177     995.9       53    SwPowerCap   |===================             |
    3771.871     1177     995.9       53    SwPowerCap   |===================             |
    3822.684     1177     996.1       53    SwPowerCap   |===================             |
    3873.452     1177     996.1       53    SwPowerCap   |===================             |
    3924.242     1177     996.1       53    SwPowerCap   |===================             |
    3974.940     1177     996.1       53    SwPowerCap   |===================             |
Average Runtime: 806.361 us
Average Throughput: 1363.55 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3956.376 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3951 J (avg 998.7 W over window)
SM Clock: avg 1316.4 MHz sd 137.1 MHz min 1185 MHz max 1965 MHz
Power: avg 890.0 W min 245.891 W max 1018.93 W
Temp: avg 51.3 C min 38 C max 53 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.106     1965     265.3       38          none   |================================|
      51.709     1965     245.9       38          none   |================================|
     102.413     1965     245.9       38          none   |================================|
     153.106     1530     339.2       47          none   |=========================       |
     203.819     1530     339.2       47          none   |=========================       |
     254.508     1320     414.6       48    SwPowerCap   |=====================           |
     305.217     1320     414.6       48    SwPowerCap   |=====================           |
     355.920     1327     493.5       50    SwPowerCap   |======================          |
     406.648     1327     493.5       50    SwPowerCap   |======================          |
     457.297     1327     572.3       51    SwPowerCap   |======================          |
     508.023     1185     572.3       51    SwPowerCap   |===================             |
     558.619     1185     639.1       51    SwPowerCap   |===================             |
     609.402     1260     719.3       51    SwPowerCap   |=====================           |
     659.993     1260     719.3       51    SwPowerCap   |=====================           |
     710.830     1275     783.3       52    SwPowerCap   |=====================           |
     761.425     1275     783.3       52    SwPowerCap   |=====================           |
     812.170     1290     868.5       52    SwPowerCap   |=====================           |
     862.786     1290     868.5       52    SwPowerCap   |=====================           |
     913.586     1290     944.3       52    SwPowerCap   |=====================           |
     964.185     1290     944.3       52    SwPowerCap   |=====================           |
    1015.031     1290    1018.9       52    SwPowerCap   |=====================           |
    1065.631     1290    1018.9       52    SwPowerCap   |=====================           |
    1116.488     1282    1003.3       52    SwPowerCap   |=====================           |
    1167.120     1282    1003.3       52    SwPowerCap   |=====================           |
    1217.984     1290    1002.1       52    SwPowerCap   |=====================           |
    1268.592     1290    1002.1       52    SwPowerCap   |=====================           |
    1319.451     1290     997.3       52    SwPowerCap   |=====================           |
    1370.053     1290     997.3       52    SwPowerCap   |=====================           |
    1420.848     1282     993.0       52    SwPowerCap   |=====================           |
    1471.458     1282     993.0       52    SwPowerCap   |=====================           |
    1522.206     1260     992.2       52    SwPowerCap   |=====================           |
    1572.814     1260     992.2       52    SwPowerCap   |=====================           |
    1623.614     1297     994.8       52    SwPowerCap   |=====================           |
    1674.226     1297     994.8       52    SwPowerCap   |=====================           |
    1725.142     1282     995.7       52    SwPowerCap   |=====================           |
    1775.740     1282     995.7       52    SwPowerCap   |=====================           |
    1826.490     1290     995.4       52    SwPowerCap   |=====================           |
    1877.168     1290     995.4       52    SwPowerCap   |=====================           |
    1927.898     1282     995.1       52    SwPowerCap   |=====================           |
    1978.636     1282     995.1       52    SwPowerCap   |=====================           |
    2029.339     1290     994.5       52    SwPowerCap   |=====================           |
    2080.059     1290     994.5       52    SwPowerCap   |=====================           |
    2130.797     1290     994.1       52    SwPowerCap   |=====================           |
    2181.538     1290     994.1       52    SwPowerCap   |=====================           |
    2232.268     1297     993.8       52    SwPowerCap   |=====================           |
    2283.006     1297     993.8       52    SwPowerCap   |=====================           |
    2333.726     1282     994.2       52    SwPowerCap   |=====================           |
    2384.472     1282     994.2       52    SwPowerCap   |=====================           |
    2435.132     1297     994.1       52    SwPowerCap   |=====================           |
    2485.879     1297     994.1       52    SwPowerCap   |=====================           |
    2536.479     1297     993.6       52    SwPowerCap   |=====================           |
    2587.192     1297     993.6       52    SwPowerCap   |=====================           |
    2637.888     1290     993.7       52    SwPowerCap   |=====================           |
    2688.673     1290     993.7       52    SwPowerCap   |=====================           |
    2739.397     1282     993.0       52    SwPowerCap   |=====================           |
    2789.989     1282     993.0       52    SwPowerCap   |=====================           |
    2840.705     1297     993.4       52    SwPowerCap   |=====================           |
    2891.381     1297     993.4       52    SwPowerCap   |=====================           |
    2942.096     1297     993.3       52    SwPowerCap   |=====================           |
    2992.816     1297     993.3       52    SwPowerCap   |=====================           |
    3043.594     1282     993.5       52    SwPowerCap   |=====================           |
    3094.333     1282     993.5       52    SwPowerCap   |=====================           |
    3145.087     1282     994.1       52    SwPowerCap   |=====================           |
    3195.797     1282     994.1       52    SwPowerCap   |=====================           |
    3246.541     1290     994.8       53    SwPowerCap   |=====================           |
    3297.317     1290     994.8       53    SwPowerCap   |=====================           |
    3348.069     1260     994.5       53    SwPowerCap   |=====================           |
    3398.820     1260     994.5       53    SwPowerCap   |=====================           |
    3449.509     1260     994.1       53    SwPowerCap   |=====================           |
    3500.266     1260     994.1       53    SwPowerCap   |=====================           |
    3550.908     1282     994.0       53    SwPowerCap   |=====================           |
    3601.631     1282     994.0       53    SwPowerCap   |=====================           |
    3652.305     1260     994.9       53    SwPowerCap   |=====================           |
    3702.993     1260     994.9       53    SwPowerCap   |=====================           |
    3753.712     1282     994.7       53    SwPowerCap   |=====================           |
    3804.310     1282     994.7       53    SwPowerCap   |=====================           |
    3855.047     1290     994.9       53    SwPowerCap   |=====================           |
    3905.713     1290     994.9       53    SwPowerCap   |=====================           |
Average Runtime: 790.566 us
Average Throughput: 1390.79 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3964.516 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3931 J (avg 991.6 W over window)
SM Clock: avg 1303.9 MHz sd 133.5 MHz min 1237 MHz max 1965 MHz
Power: avg 895.4 W min 260.601 W max 1012.05 W
Temp: avg 60.8 C min 47 C max 63 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.196     1965     260.6       47          none   |================================|
      51.829     1965     260.6       47          none   |================================|
     102.661     1965     298.4       47          none   |================================|
     153.463     1297     298.4       47          none   |=====================           |
     204.307     1297     376.9       56    SwPowerCap   |=====================           |
     255.157     1327     458.1       56    SwPowerCap   |======================          |
     305.966     1327     458.1       58    SwPowerCap   |======================          |
     356.898     1327     541.1       59    SwPowerCap   |======================          |
     407.656     1327     541.1       59    SwPowerCap   |======================          |
     458.410     1312     614.5       60    SwPowerCap   |=====================           |
     509.032     1312     614.5       60    SwPowerCap   |=====================           |
     559.703     1327     680.1       61    SwPowerCap   |======================          |
     610.421     1327     680.1       61    SwPowerCap   |======================          |
     661.172     1237     760.0       60    SwPowerCap   |====================            |
     712.020     1237     760.0       60    SwPowerCap   |====================            |
     762.888     1275     829.8       61    SwPowerCap   |=====================           |
     813.667     1275     829.8       61    SwPowerCap   |=====================           |
     864.496     1267     902.9       61    SwPowerCap   |=====================           |
     915.265     1267     902.9       61    SwPowerCap   |=====================           |
     966.089     1297     976.4       61    SwPowerCap   |=====================           |
    1016.882     1297     976.4       61    SwPowerCap   |=====================           |
    1067.708     1282    1012.0       61    SwPowerCap   |=====================           |
    1118.588     1282    1012.0       61    SwPowerCap   |=====================           |
    1169.453     1267    1005.5       61    SwPowerCap   |=====================           |
    1220.289     1267    1005.5       61    SwPowerCap   |=====================           |
    1271.127     1275    1001.7       61    SwPowerCap   |=====================           |
    1321.948     1275    1001.7       61    SwPowerCap   |=====================           |
    1372.797     1267     996.0       62    SwPowerCap   |=====================           |
    1423.527     1267     996.0       62    SwPowerCap   |=====================           |
    1474.290     1267     990.6       62    SwPowerCap   |=====================           |
    1524.989     1267     990.6       62    SwPowerCap   |=====================           |
    1575.733     1282     987.9       62    SwPowerCap   |=====================           |
    1626.367     1282     987.9       62    SwPowerCap   |=====================           |
    1677.296     1267     992.8       62    SwPowerCap   |=====================           |
    1727.981     1267     992.8       62    SwPowerCap   |=====================           |
    1778.970     1282     995.4       62    SwPowerCap   |=====================           |
    1829.654     1282     995.4       62    SwPowerCap   |=====================           |
    1880.568     1282     995.9       62    SwPowerCap   |=====================           |
    1931.279     1282     995.9       62    SwPowerCap   |=====================           |
    1982.256     1267     995.9       62    SwPowerCap   |=====================           |
    2032.963     1267     995.9       62    SwPowerCap   |=====================           |
    2083.887     1282     995.4       62    SwPowerCap   |=====================           |
    2134.584     1282     995.4       62    SwPowerCap   |=====================           |
    2185.508     1267     996.7       62    SwPowerCap   |=====================           |
    2236.178     1267     996.7       62    SwPowerCap   |=====================           |
    2287.164     1267     996.6       62    SwPowerCap   |=====================           |
    2337.840     1267     996.6       62    SwPowerCap   |=====================           |
    2388.891     1267     995.9       62    SwPowerCap   |=====================           |
    2439.589     1267     995.9       62    SwPowerCap   |=====================           |
    2490.360     1267     996.3       62    SwPowerCap   |=====================           |
    2541.033     1267     996.3       62    SwPowerCap   |=====================           |
    2591.770     1267     996.2       62    SwPowerCap   |=====================           |
    2642.489     1267     996.2       62    SwPowerCap   |=====================           |
    2693.308     1275     995.9       62    SwPowerCap   |=====================           |
    2744.113     1275     995.9       62    SwPowerCap   |=====================           |
    2794.948     1267     995.8       62    SwPowerCap   |=====================           |
    2845.797     1267     995.8       62    SwPowerCap   |=====================           |
    2896.666     1267     996.1       62    SwPowerCap   |=====================           |
    2947.486     1267     996.1       62    SwPowerCap   |=====================           |
    2998.296     1275     996.0       62    SwPowerCap   |=====================           |
    3049.089     1275     996.0       62    SwPowerCap   |=====================           |
    3099.888     1267     996.1       62    SwPowerCap   |=====================           |
    3150.669     1267     996.1       62    SwPowerCap   |=====================           |
    3201.482     1267     995.7       62    SwPowerCap   |=====================           |
    3252.279     1267     995.7       62    SwPowerCap   |=====================           |
    3303.112     1282     996.3       62    SwPowerCap   |=====================           |
    3353.947     1282     996.3       62    SwPowerCap   |=====================           |
    3404.754     1267     997.0       63    SwPowerCap   |=====================           |
    3455.523     1267     997.0       63    SwPowerCap   |=====================           |
    3506.243     1267     997.2       63    SwPowerCap   |=====================           |
    3556.950     1267     997.2       63    SwPowerCap   |=====================           |
    3607.735     1267     997.2       63    SwPowerCap   |=====================           |
    3658.535     1275     997.9       63    SwPowerCap   |=====================           |
    3709.393     1275     997.9       63    SwPowerCap   |=====================           |
    3760.179     1267     997.5       63    SwPowerCap   |=====================           |
    3811.022     1267     997.5       63    SwPowerCap   |=====================           |
    3861.828     1275     997.6       63    SwPowerCap   |=====================           |
    3912.635     1275     997.6       63    SwPowerCap   |=====================           |
Average Runtime: 793.795 us
Average Throughput: 1385.13 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3928.237 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3880 J (avg 987.9 W over window)
SM Clock: avg 1315.2 MHz sd 107.7 MHz min 1237 MHz max 1965 MHz
Power: avg 889.7 W min 241.084 W max 1002.34 W
Temp: avg 45.0 C min 31 C max 46 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.204     1965     241.1       31          none   |================================|
      54.031     1965     241.1       31          none   |================================|
     105.094     1357     327.9       40    SwPowerCap   |======================          |
     155.899     1357     327.9       40    SwPowerCap   |======================          |
     206.949     1335     392.2       42    SwPowerCap   |======================          |
     257.698     1335     392.2       42    SwPowerCap   |======================          |
     308.684     1320     469.9       43    SwPowerCap   |=====================           |
     359.397     1320     469.9       43    SwPowerCap   |=====================           |
     410.291     1320     548.7       44    SwPowerCap   |=====================           |
     461.122     1320     548.7       44    SwPowerCap   |=====================           |
     512.084     1237     637.8       44    SwPowerCap   |====================            |
     562.848     1237     637.8       44    SwPowerCap   |====================            |
     613.754     1290     700.5       44    SwPowerCap   |=====================           |
     664.580     1290     700.5       44    SwPowerCap   |=====================           |
     715.451     1290     785.1       45    SwPowerCap   |=====================           |
     766.293     1290     785.1       45    SwPowerCap   |=====================           |
     817.199     1312     859.3       45    SwPowerCap   |=====================           |
     868.153     1312     859.3       45    SwPowerCap   |=====================           |
     919.073     1290     921.8       45    SwPowerCap   |=====================           |
     970.024     1290     921.8       45    SwPowerCap   |=====================           |
    1020.947     1312     999.4       45    SwPowerCap   |=====================           |
    1071.877     1312     999.4       45    SwPowerCap   |=====================           |
    1122.805     1312    1002.3       45    SwPowerCap   |=====================           |
    1173.745     1312    1002.3       45    SwPowerCap   |=====================           |
    1224.682     1305     999.2       46    SwPowerCap   |=====================           |
    1275.579     1305     999.2       46    SwPowerCap   |=====================           |
    1326.495     1297     996.4       46    SwPowerCap   |=====================           |
    1377.317     1297     996.4       46    SwPowerCap   |=====================           |
    1428.229     1297     992.7       46    SwPowerCap   |=====================           |
    1479.242     1297     992.7       46    SwPowerCap   |=====================           |
    1530.171     1282     991.3       46    SwPowerCap   |=====================           |
    1581.095     1282     991.3       46    SwPowerCap   |=====================           |
    1631.959     1305     995.1       46    SwPowerCap   |=====================           |
    1682.907     1305     995.1       46    SwPowerCap   |=====================           |
    1733.721     1305     996.5       46    SwPowerCap   |=====================           |
    1784.646     1305     996.5       46    SwPowerCap   |=====================           |
    1835.485     1305     997.0       46    SwPowerCap   |=====================           |
    1886.445     1305     997.0       46    SwPowerCap   |=====================           |
    1937.327     1282     996.2       46    SwPowerCap   |=====================           |
    1988.238     1282     996.2       46    SwPowerCap   |=====================           |
    2039.182     1282     995.8       46    SwPowerCap   |=====================           |
    2089.390     1282     995.8       46    SwPowerCap   |=====================           |
    2140.303     1305     995.5       46    SwPowerCap   |=====================           |
    2191.172     1305     995.5       46    SwPowerCap   |=====================           |
    2242.092     1297     994.8       46    SwPowerCap   |=====================           |
    2292.935     1297     994.8       46    SwPowerCap   |=====================           |
    2343.909     1282     994.4       46    SwPowerCap   |=====================           |
    2394.764     1282     994.4       46    SwPowerCap   |=====================           |
    2445.675     1282     994.6       46    SwPowerCap   |=====================           |
    2496.730     1282     994.6       46    SwPowerCap   |=====================           |
    2547.729     1282     994.8       46    SwPowerCap   |=====================           |
    2598.853     1282     994.8       46    SwPowerCap   |=====================           |
    2649.706     1282     994.3       46    SwPowerCap   |=====================           |
    2700.884     1282     994.3       46    SwPowerCap   |=====================           |
    2751.763     1305     994.2       46    SwPowerCap   |=====================           |
    2802.795     1297     994.2       46    SwPowerCap   |=====================           |
    2853.798     1297     994.3       46    SwPowerCap   |=====================           |
    2904.854     1282     994.3       46    SwPowerCap   |=====================           |
    2955.824     1282     994.2       46    SwPowerCap   |=====================           |
    3006.774     1305     994.8       46    SwPowerCap   |=====================           |
    3057.758     1305     994.8       46    SwPowerCap   |=====================           |
    3108.634     1297     994.8       46    SwPowerCap   |=====================           |
    3159.570     1297     994.8       46    SwPowerCap   |=====================           |
    3210.458     1282     994.8       46    SwPowerCap   |=====================           |
    3261.464     1282     994.8       46    SwPowerCap   |=====================           |
    3312.388     1282     995.1       46    SwPowerCap   |=====================           |
    3363.361     1282     995.1       46    SwPowerCap   |=====================           |
    3414.286     1305     994.8       46    SwPowerCap   |=====================           |
    3465.411     1305     994.8       46    SwPowerCap   |=====================           |
    3516.345     1305     994.8       46    SwPowerCap   |=====================           |
    3567.242     1305     994.8       46    SwPowerCap   |=====================           |
    3618.094     1305     995.4       46    SwPowerCap   |=====================           |
    3668.853     1305     995.4       46    SwPowerCap   |=====================           |
    3719.718     1297     995.1       46    SwPowerCap   |=====================           |
    3770.508     1297     995.1       46    SwPowerCap   |=====================           |
    3821.386     1297     995.2       46    SwPowerCap   |=====================           |
    3872.261     1297     995.2       46    SwPowerCap   |=====================           |
Average Runtime: 781.553 us
Average Throughput: 1406.83 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 4014.983 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3974 J (avg 990.0 W over window)
SM Clock: avg 1260.1 MHz sd 117.2 MHz min 1192 MHz max 1965 MHz
Power: avg 898.0 W min 252.544 W max 1015.46 W
Temp: avg 51.9 C min 38 C max 54 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.129     1965     252.5       38          none   |================================|
      54.083     1965     252.5       38          none   |================================|
     105.083     1305     341.3       47    SwPowerCap   |=====================           |
     155.988     1305     341.3       47    SwPowerCap   |=====================           |
     207.005     1237     407.2       48    SwPowerCap   |====================            |
     257.795     1237     407.2       48    SwPowerCap   |====================            |
     308.861     1335     496.3       50    SwPowerCap   |======================          |
     359.604     1335     496.3       50    SwPowerCap   |======================          |
     410.686     1305     573.9       50    SwPowerCap   |=====================           |
     461.448     1305     573.9       50    SwPowerCap   |=====================           |
     512.504     1305     637.5       51    SwPowerCap   |=====================           |
     563.316     1305     637.5       51    SwPowerCap   |=====================           |
     614.356     1237     720.8       51    SwPowerCap   |====================            |
     665.125     1237     720.8       51    SwPowerCap   |====================            |
     716.083     1200     793.9       51    SwPowerCap   |====================            |
     766.873     1200     793.9       51    SwPowerCap   |====================            |
     817.794     1230     867.7       51    SwPowerCap   |====================            |
     868.520     1230     867.7       51    SwPowerCap   |====================            |
     919.417     1237     941.4       52    SwPowerCap   |====================            |
     970.148     1237     941.4       52    SwPowerCap   |====================            |
    1021.083     1237    1015.5       52    SwPowerCap   |====================            |
    1071.830     1237    1015.5       52    SwPowerCap   |====================            |
    1122.843     1260    1004.0       52    SwPowerCap   |=====================           |
    1173.695     1260    1004.0       52    SwPowerCap   |=====================           |
    1224.710     1230    1002.7       52    SwPowerCap   |====================            |
    1275.436     1230    1002.7       52    SwPowerCap   |====================            |
    1326.475     1260     997.4       52    SwPowerCap   |=====================           |
    1377.215     1260     997.4       52    SwPowerCap   |=====================           |
    1428.216     1192     994.8       52    SwPowerCap   |===================             |
    1478.952     1192     994.8       52    SwPowerCap   |===================             |
    1529.937     1230     993.0       52    SwPowerCap   |====================            |
    1580.670     1230     993.0       52    SwPowerCap   |====================            |
    1630.869     1237     996.0       53    SwPowerCap   |====================            |
    1681.483     1237     996.0       53    SwPowerCap   |====================            |
    1732.275     1230     996.5       53    SwPowerCap   |====================            |
    1782.904     1230     996.5       53    SwPowerCap   |====================            |
    1833.659     1260     997.4       53    SwPowerCap   |=====================           |
    1884.297     1260     997.4       53    SwPowerCap   |=====================           |
    1935.135     1230     998.3       53    SwPowerCap   |====================            |
    1985.778     1230     998.3       53    SwPowerCap   |====================            |
    2036.667     1192     998.6       53    SwPowerCap   |===================             |
    2087.297     1192     998.6       53    SwPowerCap   |===================             |
    2138.231     1230     997.4       53    SwPowerCap   |====================            |
    2188.861     1230     997.4       53    SwPowerCap   |====================            |
    2239.729     1230     997.5       53    SwPowerCap   |====================            |
    2290.355     1230     997.5       53    SwPowerCap   |====================            |
    2341.217     1260     997.4       53    SwPowerCap   |=====================           |
    2391.847     1260     997.4       53    SwPowerCap   |=====================           |
    2442.732     1230     997.2       53    SwPowerCap   |====================            |
    2493.354     1230     997.2       53    SwPowerCap   |====================            |
    2544.170     1230     997.2       53    SwPowerCap   |====================            |
    2594.792     1230     997.2       53    SwPowerCap   |====================            |
    2645.541     1230     997.3       53    SwPowerCap   |====================            |
    2696.170     1230     997.3       53    SwPowerCap   |====================            |
    2746.989     1230     997.1       53    SwPowerCap   |====================            |
    2797.604     1230     997.1       53    SwPowerCap   |====================            |
    2848.359     1230     997.4       53    SwPowerCap   |====================            |
    2899.008     1230     997.4       53    SwPowerCap   |====================            |
    2949.835     1230     998.1       53    SwPowerCap   |====================            |
    3000.486     1230     998.1       53    SwPowerCap   |====================            |
    3051.338     1230     997.1       53    SwPowerCap   |====================            |
    3101.968     1230     997.1       53    SwPowerCap   |====================            |
    3152.869     1230     997.1       53    SwPowerCap   |====================            |
    3203.820     1230     997.1       53    SwPowerCap   |====================            |
    3254.731     1230     996.3       53    SwPowerCap   |====================            |
    3305.358     1237     996.3       53    SwPowerCap   |====================            |
    3356.217     1237     996.3       53    SwPowerCap   |====================            |
    3406.851     1237     996.5       53    SwPowerCap   |====================            |
    3457.721     1237     996.5       53    SwPowerCap   |====================            |
    3508.357     1230     996.4       53    SwPowerCap   |====================            |
    3559.165     1230     996.4       53    SwPowerCap   |====================            |
    3609.794     1275     997.0       54    SwPowerCap   |=====================           |
    3660.540     1275     997.0       54    SwPowerCap   |=====================           |
    3711.217     1230     997.0       54    SwPowerCap   |====================            |
    3761.919     1230     997.0       54    SwPowerCap   |====================            |
    3812.680     1237     996.8       54    SwPowerCap   |====================            |
    3863.310     1237     996.8       54    SwPowerCap   |====================            |
    3913.535     1237     995.8       54    SwPowerCap   |====================            |
    3964.282     1237     995.8       54    SwPowerCap   |====================            |
Average Runtime: 798.662 us
Average Throughput: 1376.69 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3968.712 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3865 J (avg 973.9 W over window)
SM Clock: avg 1306.6 MHz sd 133.9 MHz min 1162 MHz max 1965 MHz
Power: avg 886.6 W min 256.456 W max 1011.47 W
Temp: avg 57.4 C min 44 C max 59 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.130     1965     256.5       44          none   |================================|
      51.911     1965     274.2       44          none   |================================|
     102.831     1965     274.2       44          none   |================================|
     154.617     1237     359.0       54    SwPowerCap   |====================            |
     205.642     1237     359.0       54    SwPowerCap   |====================            |
     256.331     1305     435.0       55    SwPowerCap   |=====================           |
     307.191     1305     435.0       55    SwPowerCap   |=====================           |
     357.992     1327     513.3       56    SwPowerCap   |======================          |
     409.925     1327     513.3       56    SwPowerCap   |======================          |
     460.600     1320     591.0       57    SwPowerCap   |=====================           |
     511.569     1320     591.0       57    SwPowerCap   |=====================           |
     562.196     1162     662.0       56    SwPowerCap   |===================             |
     613.110     1162     662.0       56    SwPowerCap   |===================             |
     663.672     1275     721.4       56    SwPowerCap   |=====================           |
     713.836     1275     721.4       56    SwPowerCap   |=====================           |
     764.584     1290     804.4       57    SwPowerCap   |=====================           |
     815.519     1290     804.4       57    SwPowerCap   |=====================           |
     866.261     1275     866.1       57    SwPowerCap   |=====================           |
     917.183     1275     866.1       57    SwPowerCap   |=====================           |
     967.947     1297     952.7       57    SwPowerCap   |=====================           |
    1018.821     1297     952.7       57    SwPowerCap   |=====================           |
    1069.553     1297    1011.5       58    SwPowerCap   |=====================           |
    1120.602     1297    1011.5       58    SwPowerCap   |=====================           |
    1171.310     1275     999.4       58    SwPowerCap   |=====================           |
    1222.307     1275     999.4       58    SwPowerCap   |=====================           |
    1273.006     1275     995.8       58    SwPowerCap   |=====================           |
    1323.917     1275     995.8       58    SwPowerCap   |=====================           |
    1374.674     1275     990.9       58    SwPowerCap   |=====================           |
    1425.551     1275     986.5       58    SwPowerCap   |=====================           |
    1476.274     1275     986.5       58    SwPowerCap   |=====================           |
    1527.249     1297     988.7       58    SwPowerCap   |=====================           |
    1577.909     1297     988.7       58    SwPowerCap   |=====================           |
    1628.878     1275     994.5       58    SwPowerCap   |=====================           |
    1679.539     1275     994.5       58    SwPowerCap   |=====================           |
    1730.527     1275     994.1       58    SwPowerCap   |=====================           |
    1781.203     1275     994.1       58    SwPowerCap   |=====================           |
    1832.133     1275     991.4       58    SwPowerCap   |=====================           |
    1882.806     1275     991.4       58    SwPowerCap   |=====================           |
    1933.702     1275     990.2       58    SwPowerCap   |=====================           |
    1984.427     1275     990.2       58    SwPowerCap   |=====================           |
    2035.333     1275     990.1       58    SwPowerCap   |=====================           |
    2086.079     1275     990.1       58    SwPowerCap   |=====================           |
    2137.116     1305     992.2       59    SwPowerCap   |=====================           |
    2187.814     1305     992.2       59    SwPowerCap   |=====================           |
    2238.852     1290     993.7       59    SwPowerCap   |=====================           |
    2290.581     1290     993.7       59    SwPowerCap   |=====================           |
    2341.442     1290     993.1       58    SwPowerCap   |=====================           |
    2392.107     1290     993.1       58    SwPowerCap   |=====================           |
    2442.953     1275     992.0       58    SwPowerCap   |=====================           |
    2493.663     1275     992.0       58    SwPowerCap   |=====================           |
    2544.521     1275     989.2       59    SwPowerCap   |=====================           |
    2595.199     1275     989.2       59    SwPowerCap   |=====================           |
    2646.107     1275     988.2       59    SwPowerCap   |=====================           |
    2696.816     1275     988.2       59    SwPowerCap   |=====================           |
    2747.822     1275     989.9       59    SwPowerCap   |=====================           |
    2798.436     1275     989.9       59    SwPowerCap   |=====================           |
    2849.324     1275     989.8       58    SwPowerCap   |=====================           |
    2899.971     1275     989.8       58    SwPowerCap   |=====================           |
    2950.825     1275     990.6       58    SwPowerCap   |=====================           |
    3001.469     1275     990.6       58    SwPowerCap   |=====================           |
    3052.335     1297     991.0       58    SwPowerCap   |=====================           |
    3104.061     1297     991.0       58    SwPowerCap   |=====================           |
    3155.058     1297     990.3       59    SwPowerCap   |=====================           |
    3205.714     1297     990.3       59    SwPowerCap   |=====================           |
    3256.651     1275     989.9       59    SwPowerCap   |=====================           |
    3307.518     1275     989.9       59    SwPowerCap   |=====================           |
    3358.347     1275     988.9       59    SwPowerCap   |=====================           |
    3409.103     1275     988.9       59    SwPowerCap   |=====================           |
    3459.981     1275     989.3       59    SwPowerCap   |=====================           |
    3510.837     1275     989.3       59    SwPowerCap   |=====================           |
    3561.711     1275     989.9       59    SwPowerCap   |=====================           |
    3612.633     1275     989.9       59    SwPowerCap   |=====================           |
    3663.538     1275     989.9       59    SwPowerCap   |=====================           |
    3714.577     1275     989.9       59    SwPowerCap   |=====================           |
    3765.453     1297     992.1       59    SwPowerCap   |=====================           |
    3816.339     1297     992.1       59    SwPowerCap   |=====================           |
    3867.192     1290     991.8       59    SwPowerCap   |=====================           |
    3918.086     1290     991.8       59    SwPowerCap   |=====================           |
Average Runtime: 791.183 us
Average Throughput: 1389.71 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3968.773 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3947 J (avg 994.7 W over window)
SM Clock: avg 1287.0 MHz sd 146.0 MHz min 1170 MHz max 1965 MHz
Power: avg 892.5 W min 245.725 W max 1025.6 W
Temp: avg 52.0 C min 38 C max 54 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.170     1965     245.7       38          none   |================================|
      51.461     1965     247.1       38          none   |================================|
     102.391     1965     247.1       38          none   |================================|
     153.149     1462     345.1       44          none   |========================        |
     204.098     1462     345.1       44          none   |========================        |
     254.919     1252     420.9       48    SwPowerCap   |====================            |
     305.910     1252     420.9       48    SwPowerCap   |====================            |
     356.673     1275     504.5       49    SwPowerCap   |=====================           |
     407.553     1290     504.5       49    SwPowerCap   |=====================           |
     458.392     1290     584.6       50    SwPowerCap   |=====================           |
     509.298     1170     584.6       50    SwPowerCap   |===================             |
     560.214     1170     658.8       51    SwPowerCap   |===================             |
     611.107     1207     730.1       51    SwPowerCap   |====================            |
     661.997     1207     730.1       51    SwPowerCap   |====================            |
     712.882     1185     805.4       51    SwPowerCap   |===================             |
     763.865     1185     805.4       51    SwPowerCap   |===================             |
     814.684     1207     877.8       51    SwPowerCap   |====================            |
     865.605     1207     877.8       51    SwPowerCap   |====================            |
     916.479     1237     952.1       52    SwPowerCap   |====================            |
     967.314     1237     952.1       52    SwPowerCap   |====================            |
    1018.242     1207    1025.6       52    SwPowerCap   |====================            |
    1069.099     1207    1025.6       52    SwPowerCap   |====================            |
    1119.966     1222    1007.8       52    SwPowerCap   |====================            |
    1170.777     1222    1007.8       52    SwPowerCap   |====================            |
    1221.656     1200     998.9       52    SwPowerCap   |====================            |
    1272.546     1200     998.9       52    SwPowerCap   |====================            |
    1323.406     1215     995.7       53    SwPowerCap   |====================            |
    1374.315     1215     995.7       53    SwPowerCap   |====================            |
    1425.203     1230     991.0       53    SwPowerCap   |====================            |
    1476.099     1230     991.0       53    SwPowerCap   |====================            |
    1526.973     1237     989.4       53    SwPowerCap   |====================            |
    1577.838     1237     989.4       53    SwPowerCap   |====================            |
    1628.718     1207     992.7       53    SwPowerCap   |====================            |
    1679.630     1207     992.7       53    SwPowerCap   |====================            |
    1730.678     1222     993.4       53    SwPowerCap   |====================            |
    1781.727     1222     993.4       53    SwPowerCap   |====================            |
    1832.549     1185     997.0       53    SwPowerCap   |===================             |
    1883.496     1185     997.0       53    SwPowerCap   |===================             |
    1934.351     1170     996.8       53    SwPowerCap   |===================             |
    1985.189     1170     996.8       53    SwPowerCap   |===================             |
    2036.127     1222     996.4       53    SwPowerCap   |====================            |
    2086.970     1222     996.4       53    SwPowerCap   |====================            |
    2137.905     1297     995.0       53    SwPowerCap   |=====================           |
    2188.784     1297     995.0       53    SwPowerCap   |=====================           |
    2239.718     1297     995.0       54    SwPowerCap   |=====================           |
    2290.613     1297     995.0       54    SwPowerCap   |=====================           |
    2341.469     1297     995.2       53    SwPowerCap   |=====================           |
    2392.383     1297     995.2       53    SwPowerCap   |=====================           |
    2443.335     1297     995.3       54    SwPowerCap   |=====================           |
    2494.238     1297     995.3       54    SwPowerCap   |=====================           |
    2545.151     1290     995.7       54    SwPowerCap   |=====================           |
    2596.089     1290     995.7       54    SwPowerCap   |=====================           |
    2646.985     1290     996.1       54    SwPowerCap   |=====================           |
    2697.841     1290     996.1       54    SwPowerCap   |=====================           |
    2748.728     1297     995.6       54    SwPowerCap   |=====================           |
    2799.819     1297     995.6       54    SwPowerCap   |=====================           |
    2850.661     1305     994.6       54    SwPowerCap   |=====================           |
    2900.969     1305     994.6       54    SwPowerCap   |=====================           |
    2951.839     1305     994.9       54    SwPowerCap   |=====================           |
    3002.629     1305     994.9       54    SwPowerCap   |=====================           |
    3053.493     1305     995.1       54    SwPowerCap   |=====================           |
    3104.387     1305     995.1       54    SwPowerCap   |=====================           |
    3155.156     1305     995.5       54    SwPowerCap   |=====================           |
    3206.125     1305     995.5       54    SwPowerCap   |=====================           |
    3256.896     1305     994.8       54    SwPowerCap   |=====================           |
    3307.974     1305     994.8       54    SwPowerCap   |=====================           |
    3358.716     1305     994.1       54    SwPowerCap   |=====================           |
    3409.768     1275     994.1       54    SwPowerCap   |=====================           |
    3460.590     1275     994.1       54    SwPowerCap   |=====================           |
    3511.623     1275     994.1       54    SwPowerCap   |=====================           |
    3562.330     1275     993.8       54    SwPowerCap   |=====================           |
    3613.303     1275     992.6       54    SwPowerCap   |=====================           |
    3664.033     1275     992.6       54    SwPowerCap   |=====================           |
    3714.911     1290     993.0       54    SwPowerCap   |=====================           |
    3765.718     1290     993.0       54    SwPowerCap   |=====================           |
    3816.713     1275     992.9       54    SwPowerCap   |=====================           |
    3867.484     1275     992.9       54    SwPowerCap   |=====================           |
    3918.486     1297     993.7       54    SwPowerCap   |=====================           |
Average Runtime: 781.743 us
Average Throughput: 1406.49 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3940.137 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3936 J (avg 999.2 W over window)
SM Clock: avg 1316.9 MHz sd 136.3 MHz min 1245 MHz max 1965 MHz
Power: avg 889.7 W min 255.078 W max 1019.54 W
Temp: avg 55.5 C min 41 C max 57 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.322     1965     255.1       41          none   |================================|
      52.883     1965     271.7       48          none   |================================|
     103.568     1965     271.7       48          none   |================================|
     154.086     1515     361.5       48          none   |=========================       |
     204.437     1515     361.5       48          none   |=========================       |
     254.866     1312     436.0       52    SwPowerCap   |=====================           |
     305.189     1312     436.0       52    SwPowerCap   |=====================           |
     355.592     1335     515.1       52    SwPowerCap   |======================          |
     405.711     1335     515.1       52    SwPowerCap   |======================          |
     456.090     1342     591.6       53    SwPowerCap   |======================          |
     506.457     1342     591.6       53    SwPowerCap   |======================          |
     556.957     1245     664.1       54    SwPowerCap   |====================            |
     607.542     1245     664.1       54    SwPowerCap   |====================            |
     658.023     1245     735.8       54    SwPowerCap   |====================            |
     708.159     1245     735.8       54    SwPowerCap   |====================            |
     759.040     1282     798.6       54    SwPowerCap   |=====================           |
     809.186     1282     798.6       54    SwPowerCap   |=====================           |
     859.560     1260     885.4       55    SwPowerCap   |=====================           |
     909.717     1260     885.4       55    SwPowerCap   |=====================           |
     960.158     1297     960.7       56    SwPowerCap   |=====================           |
    1011.344     1297     960.7       56    SwPowerCap   |=====================           |
    1062.475     1297    1019.5       56    SwPowerCap   |=====================           |
    1113.700     1297    1019.5       56    SwPowerCap   |=====================           |
    1164.045     1260    1002.7       56    SwPowerCap   |=====================           |
    1214.333     1260    1002.7       56    SwPowerCap   |=====================           |
    1265.212     1320     999.2       56    SwPowerCap   |=====================           |
    1315.511     1320     999.2       56    SwPowerCap   |=====================           |
    1366.086     1290     994.3       56    SwPowerCap   |=====================           |
    1416.593     1290     994.3       56    SwPowerCap   |=====================           |
    1467.388     1305     991.0       56    SwPowerCap   |=====================           |
    1518.106     1305     991.0       56    SwPowerCap   |=====================           |
    1568.623     1260     991.3       56    SwPowerCap   |=====================           |
    1618.891     1260     991.3       56    SwPowerCap   |=====================           |
    1669.907     1260     993.5       56    SwPowerCap   |=====================           |
    1720.216     1260     993.5       56    SwPowerCap   |=====================           |
    1770.336     1282     994.5       57    SwPowerCap   |=====================           |
    1820.766     1282     994.5       57    SwPowerCap   |=====================           |
    1871.642     1305     991.8       57    SwPowerCap   |=====================           |
    1921.849     1305     991.8       57    SwPowerCap   |=====================           |
    1972.796     1290     992.8       57    SwPowerCap   |=====================           |
    2023.581     1267     992.8       57    SwPowerCap   |=====================           |
    2074.166     1267     992.2       57    SwPowerCap   |=====================           |
    2124.634     1275     992.0       57    SwPowerCap   |=====================           |
    2175.092     1275     992.0       57    SwPowerCap   |=====================           |
    2225.632     1297     994.4       57    SwPowerCap   |=====================           |
    2276.605     1297     994.4       57    SwPowerCap   |=====================           |
    2326.963     1282     993.1       57    SwPowerCap   |=====================           |
    2377.096     1282     993.1       57    SwPowerCap   |=====================           |
    2427.506     1275     993.0       57    SwPowerCap   |=====================           |
    2477.638     1275     993.0       57    SwPowerCap   |=====================           |
    2527.822     1290     993.1       57    SwPowerCap   |=====================           |
    2578.084     1290     993.1       57    SwPowerCap   |=====================           |
    2628.505     1282     993.7       57    SwPowerCap   |=====================           |
    2679.076     1282     993.7       57    SwPowerCap   |=====================           |
    2729.884     1260     994.1       57    SwPowerCap   |=====================           |
    2780.182     1260     994.1       57    SwPowerCap   |=====================           |
    2830.515     1260     994.7       57    SwPowerCap   |=====================           |
    2881.020     1260     994.7       57    SwPowerCap   |=====================           |
    2931.183     1290     992.9       57    SwPowerCap   |=====================           |
    2981.786     1290     992.9       57    SwPowerCap   |=====================           |
    3031.943     1297     992.4       57    SwPowerCap   |=====================           |
    3082.564     1297     992.4       57    SwPowerCap   |=====================           |
    3132.856     1275     992.5       57    SwPowerCap   |=====================           |
    3183.409     1275     992.5       57    SwPowerCap   |=====================           |
    3233.868     1290     993.8       57    SwPowerCap   |=====================           |
    3284.663     1290     993.8       57    SwPowerCap   |=====================           |
    3335.156     1275     994.0       57    SwPowerCap   |=====================           |
    3385.698     1275     994.0       57    SwPowerCap   |=====================           |
    3435.926     1297     993.8       57    SwPowerCap   |=====================           |
    3486.480     1297     993.8       57    SwPowerCap   |=====================           |
    3536.649     1275     994.6       57    SwPowerCap   |=====================           |
    3587.000     1275     994.6       57    SwPowerCap   |=====================           |
    3637.393     1297     993.9       57    SwPowerCap   |=====================           |
    3687.901     1297     993.9       57    SwPowerCap   |=====================           |
    3738.637     1275     993.8       57    SwPowerCap   |=====================           |
    3788.979     1275     993.8       57    SwPowerCap   |=====================           |
    3839.511     1297     994.9       57    SwPowerCap   |=====================           |
    3889.838     1297     994.9       57    SwPowerCap   |=====================           |
Average Runtime: 784.249 us
Average Throughput: 1401.99 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3967.365 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3952 J (avg 996.2 W over window)
SM Clock: avg 1216.4 MHz sd 174.9 MHz min 1110 MHz max 1965 MHz
Power: avg 892.7 W min 254.37 W max 1016.37 W
Temp: avg 55.4 C min 42 C max 57 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.113     1965     254.4       42          none   |================================|
      51.984     1965     254.4       42          none   |================================|
     102.802     1965     314.3       42          none   |================================|
     153.833     1965     314.3       42          none   |================================|
     204.583     1207     391.1       51    SwPowerCap   |====================            |
     255.569     1207     391.1       51    SwPowerCap   |====================            |
     306.364     1170     472.6       53    SwPowerCap   |===================             |
     357.119     1170     472.6       53    SwPowerCap   |===================             |
     407.990     1207     551.7       54    SwPowerCap   |====================            |
     458.846     1207     551.7       54    SwPowerCap   |====================            |
     509.652     1215     630.0       55    SwPowerCap   |====================            |
     560.727     1215     630.0       55    SwPowerCap   |====================            |
     611.526     1222     712.3       55    SwPowerCap   |====================            |
     662.455     1222     712.3       55    SwPowerCap   |====================            |
     713.308     1110     783.1       56    SwPowerCap   |==================              |
     764.235     1110     783.1       56    SwPowerCap   |==================              |
     815.164     1170     854.0       55    SwPowerCap   |===================             |
     866.122     1170     854.0       55    SwPowerCap   |===================             |
     917.027     1162     929.4       56    SwPowerCap   |===================             |
     967.970     1162     929.4       56    SwPowerCap   |===================             |
    1018.872     1177    1002.2       56    SwPowerCap   |===================             |
    1069.791     1177    1002.2       56    SwPowerCap   |===================             |
    1120.710     1185    1016.4       56    SwPowerCap   |===================             |
    1171.644     1185    1016.4       56    SwPowerCap   |===================             |
    1222.576     1177    1015.5       56    SwPowerCap   |===================             |
    1273.454     1177    1015.5       56    SwPowerCap   |===================             |
    1324.352     1185    1007.6       56    SwPowerCap   |===================             |
    1375.123     1185    1007.6       56    SwPowerCap   |===================             |
    1426.022     1155    1004.4       56    SwPowerCap   |===================             |
    1476.828     1155    1004.4       56    SwPowerCap   |===================             |
    1527.731     1170     999.7       56    SwPowerCap   |===================             |
    1578.667     1170     999.7       56    SwPowerCap   |===================             |
    1629.447     1170     994.1       56    SwPowerCap   |===================             |
    1680.348     1170     994.1       56    SwPowerCap   |===================             |
    1731.154     1170     993.4       56    SwPowerCap   |===================             |
    1782.032     1185     993.4       56    SwPowerCap   |===================             |
    1832.977     1185     997.6       57    SwPowerCap   |===================             |
    1883.882     1170     997.0       57    SwPowerCap   |===================             |
    1934.799     1170     997.0       56    SwPowerCap   |===================             |
    1985.629     1177     997.5       56    SwPowerCap   |===================             |
    2036.552     1177     997.5       56    SwPowerCap   |===================             |
    2087.358     1177     996.9       57    SwPowerCap   |===================             |
    2138.397     1177     996.9       57    SwPowerCap   |===================             |
    2189.158     1177     996.7       57    SwPowerCap   |===================             |
    2240.108     1177     996.7       57    SwPowerCap   |===================             |
    2290.892     1170     996.1       57    SwPowerCap   |===================             |
    2341.824     1170     996.1       57    SwPowerCap   |===================             |
    2392.579     1170     994.2       57    SwPowerCap   |===================             |
    2443.599     1170     994.2       57    SwPowerCap   |===================             |
    2494.361     1170     994.4       57    SwPowerCap   |===================             |
    2544.420     1170     994.4       57    SwPowerCap   |===================             |
    2595.187     1185     995.0       57    SwPowerCap   |===================             |
    2646.160     1185     995.0       57    SwPowerCap   |===================             |
    2696.931     1170     994.8       57    SwPowerCap   |===================             |
    2747.895     1170     994.8       57    SwPowerCap   |===================             |
    2798.671     1170     994.2       57    SwPowerCap   |===================             |
    2849.761     1170     994.2       57    SwPowerCap   |===================             |
    2900.510     1170     994.1       57    SwPowerCap   |===================             |
    2951.600     1170     994.1       57    SwPowerCap   |===================             |
    3002.369     1170     993.3       57    SwPowerCap   |===================             |
    3052.422     1170     993.3       57    SwPowerCap   |===================             |
    3103.117     1170     993.4       57    SwPowerCap   |===================             |
    3154.095     1170     993.4       57    SwPowerCap   |===================             |
    3204.773     1170     993.6       57    SwPowerCap   |===================             |
    3255.708     1170     993.6       57    SwPowerCap   |===================             |
    3306.408     1177     993.6       57    SwPowerCap   |===================             |
    3357.304     1177     993.6       57    SwPowerCap   |===================             |
    3408.017     1162     993.3       57    SwPowerCap   |===================             |
    3458.974     1162     993.3       57    SwPowerCap   |===================             |
    3509.642     1185     994.1       57    SwPowerCap   |===================             |
    3560.725     1185     994.1       57    SwPowerCap   |===================             |
    3611.454     1177     993.8       57    SwPowerCap   |===================             |
    3662.339     1177     993.8       57    SwPowerCap   |===================             |
    3713.031     1177     993.7       57    SwPowerCap   |===================             |
    3763.961     1177     993.7       57    SwPowerCap   |===================             |
    3814.635     1177     994.9       57    SwPowerCap   |===================             |
    3865.665     1177     994.9       57    SwPowerCap   |===================             |
    3916.373     1177     995.0       57    SwPowerCap   |===================             |
Average Runtime: 795.838 us
Average Throughput: 1381.58 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 0: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 4019.784 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3930 J (avg 977.9 W over window)
SM Clock: avg 1224.3 MHz sd 150.1 MHz min 1170 MHz max 1965 MHz
Power: avg 889.5 W min 256.994 W max 1016.44 W
Temp: avg 52.5 C min 39 C max 54 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.102     1965     257.0       39          none   |================================|
      51.638     1965     269.8       45          none   |================================|
     102.570     1965     269.8       45          none   |================================|
     153.391     1200     358.4       48          none   |====================            |
     204.324     1200     358.4       48          none   |====================            |
     255.171     1230     435.9       49    SwPowerCap   |====================            |
     306.110     1230     435.9       49    SwPowerCap   |====================            |
     356.853     1275     512.1       51    SwPowerCap   |=====================           |
     407.890     1275     512.1       51    SwPowerCap   |=====================           |
     458.605     1237     590.6       51    SwPowerCap   |====================            |
     509.694     1237     590.6       51    SwPowerCap   |====================            |
     560.448     1207     661.4       51    SwPowerCap   |====================            |
     611.482     1207     661.4       51    SwPowerCap   |====================            |
     662.265     1192     735.0       52    SwPowerCap   |===================             |
     713.235     1192     735.0       52    SwPowerCap   |===================             |
     764.105     1170     820.8       52    SwPowerCap   |===================             |
     815.064     1170     820.8       52    SwPowerCap   |===================             |
     865.830     1207     895.1       52    SwPowerCap   |====================            |
     916.835     1207     895.1       52    SwPowerCap   |====================            |
     967.615     1170     955.0       52    SwPowerCap   |===================             |
    1018.536     1170     955.0       52    SwPowerCap   |===================             |
    1069.316     1170    1016.4       53    SwPowerCap   |===================             |
    1120.282     1170    1016.4       53    SwPowerCap   |===================             |
    1171.020     1185    1002.2       53    SwPowerCap   |===================             |
    1222.066     1185    1002.2       53    SwPowerCap   |===================             |
    1272.812     1170     998.2       53    SwPowerCap   |===================             |
    1323.805     1170     998.2       53    SwPowerCap   |===================             |
    1374.547     1170     993.1       53    SwPowerCap   |===================             |
    1425.571     1170     993.1       53    SwPowerCap   |===================             |
    1476.308     1177     990.5       53    SwPowerCap   |===================             |
    1527.337     1177     990.5       53    SwPowerCap   |===================             |
    1578.098     1170     991.5       53    SwPowerCap   |===================             |
    1629.064     1170     991.5       53    SwPowerCap   |===================             |
    1679.802     1170     989.1       53    SwPowerCap   |===================             |
    1730.799     1170     989.1       53    SwPowerCap   |===================             |
    1781.535     1170     991.4       53    SwPowerCap   |===================             |
    1832.476     1170     990.5       53    SwPowerCap   |===================             |
    1883.216     1170     990.5       53    SwPowerCap   |===================             |
    1934.209     1207     989.2       54    SwPowerCap   |====================            |
    1984.963     1207     989.2       54    SwPowerCap   |====================            |
    2035.853     1170     989.3       53    SwPowerCap   |===================             |
    2086.603     1170     989.3       53    SwPowerCap   |===================             |
    2137.564     1267     990.9       54    SwPowerCap   |=====================           |
    2188.299     1267     990.9       54    SwPowerCap   |=====================           |
    2239.329     1207     995.1       54    SwPowerCap   |====================            |
    2290.060     1207     995.1       54    SwPowerCap   |====================            |
    2341.083     1170     994.8       53    SwPowerCap   |===================             |
    2391.821     1170     994.8       53    SwPowerCap   |===================             |
    2442.851     1170     992.0       53    SwPowerCap   |===================             |
    2493.609     1170     992.0       53    SwPowerCap   |===================             |
    2544.598     1170     991.8       53    SwPowerCap   |===================             |
    2595.335     1170     991.8       53    SwPowerCap   |===================             |
    2646.325     1170     991.6       53    SwPowerCap   |===================             |
    2697.066     1170     991.6       53    SwPowerCap   |===================             |
    2748.075     1170     991.0       53    SwPowerCap   |===================             |
    2798.812     1170     991.0       53    SwPowerCap   |===================             |
    2849.732     1170     991.5       53    SwPowerCap   |===================             |
    2900.476     1170     991.5       53    SwPowerCap   |===================             |
    2951.370     1207     991.3       54    SwPowerCap   |====================            |
    3002.096     1207     991.3       54    SwPowerCap   |====================            |
    3052.912     1192     991.8       54    SwPowerCap   |===================             |
    3103.784     1192     991.8       54    SwPowerCap   |===================             |
    3154.603     1200     990.8       54    SwPowerCap   |====================            |
    3205.477     1200     990.8       54    SwPowerCap   |====================            |
    3256.387     1170     986.1       54    SwPowerCap   |===================             |
    3307.334     1170     986.1       54    SwPowerCap   |===================             |
    3358.294     1237     986.1       54    SwPowerCap   |====================            |
    3409.177     1237     986.1       54    SwPowerCap   |====================            |
    3460.066     1222     988.4       54    SwPowerCap   |====================            |
    3510.966     1222     988.4       54    SwPowerCap   |====================            |
    3561.879     1237     989.1       54    SwPowerCap   |====================            |
    3612.740     1237     989.1       54    SwPowerCap   |====================            |
    3663.600     1170     989.4       54    SwPowerCap   |===================             |
    3714.384     1170     989.4       54    SwPowerCap   |===================             |
    3765.344     1237     989.8       54    SwPowerCap   |====================            |
    3816.177     1237     989.8       54    SwPowerCap   |====================            |
    3867.064     1230     989.6       54    SwPowerCap   |====================            |
    3917.979     1230     989.6       54    SwPowerCap   |====================            |
    3968.864     1170     988.9       54    SwPowerCap   |===================             |
Average Runtime: 806.895 us
Average Throughput: 1362.65 TFLOP/s
```

</details>

### 16384x16384x4096

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 16384 * 4096
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3912.608 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3927 J (avg 1003.8 W over window)
SM Clock: avg 1265.2 MHz sd 117.6 MHz min 1207 MHz max 1965 MHz
Power: avg 895.2 W min 247.871 W max 1019.02 W
Temp: avg 51.6 C min 38 C max 53 C
Throttle: SwPowerCap
Stopping app - local entrypoint completed.

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.239     1965     247.9       38          none   |================================|
      52.568     1965     250.6       38          none   |================================|
     103.382     1357     250.6       38          none   |======================          |
     154.196     1357     339.1       43          none   |======================          |
     205.011     1282     419.7       48          none   |=====================           |
     255.806     1282     419.7       48    SwPowerCap   |=====================           |
     306.626     1327     497.9       49    SwPowerCap   |======================          |
     357.425     1327     497.9       49    SwPowerCap   |======================          |
     408.242     1282     576.1       51    SwPowerCap   |=====================           |
     459.090     1282     576.1       51    SwPowerCap   |=====================           |
     509.908     1245     653.4       51    SwPowerCap   |====================            |
     560.727     1245     653.4       51    SwPowerCap   |====================            |
     611.576     1237     712.7       51    SwPowerCap   |====================            |
     662.374     1237     712.7       51    SwPowerCap   |====================            |
     713.121     1207     795.5       51    SwPowerCap   |====================            |
     763.930     1207     795.5       51    SwPowerCap   |====================            |
     814.604     1215     869.2       51    SwPowerCap   |====================            |
     865.370     1215     869.2       51    SwPowerCap   |====================            |
     916.128     1252     943.4       52    SwPowerCap   |====================            |
     966.806     1252     943.4       52    SwPowerCap   |====================            |
    1017.637     1245    1019.0       52    SwPowerCap   |====================            |
    1068.403     1245    1019.0       52    SwPowerCap   |====================            |
    1119.202     1245    1007.3       52    SwPowerCap   |====================            |
    1170.015     1245    1007.3       52    SwPowerCap   |====================            |
    1220.829     1245    1002.1       52    SwPowerCap   |====================            |
    1271.645     1245    1002.1       52    SwPowerCap   |====================            |
    1322.433     1237     997.6       52    SwPowerCap   |====================            |
    1373.244     1237     997.6       52    SwPowerCap   |====================            |
    1424.090     1245     992.4       52    SwPowerCap   |====================            |
    1474.888     1245     992.4       52    SwPowerCap   |====================            |
    1525.668     1222     992.2       52    SwPowerCap   |====================            |
    1576.486     1222     992.2       52    SwPowerCap   |====================            |
    1627.311     1237     995.7       52    SwPowerCap   |====================            |
    1678.120     1237     995.7       52    SwPowerCap   |====================            |
    1728.879     1237     997.7       52    SwPowerCap   |====================            |
    1779.670     1237     997.7       52    SwPowerCap   |====================            |
    1830.381     1237     998.4       53    SwPowerCap   |====================            |
    1881.125     1237     998.4       53    SwPowerCap   |====================            |
    1931.851     1230     998.7       53    SwPowerCap   |====================            |
    1982.673     1230     998.7       53    SwPowerCap   |====================            |
    2033.445     1237     997.3       53    SwPowerCap   |====================            |
    2084.184     1237     997.3       53    SwPowerCap   |====================            |
    2134.979     1260     996.9       53    SwPowerCap   |=====================           |
    2185.798     1260     996.9       53    SwPowerCap   |=====================           |
    2236.607     1237     997.1       53    SwPowerCap   |====================            |
    2287.405     1237     997.1       53    SwPowerCap   |====================            |
    2338.204     1237     997.0       53    SwPowerCap   |====================            |
    2388.999     1237     997.0       53    SwPowerCap   |====================            |
    2439.811     1215     998.0       53    SwPowerCap   |====================            |
    2490.607     1215     998.0       53    SwPowerCap   |====================            |
    2541.399     1237     997.9       53    SwPowerCap   |====================            |
    2592.196     1237     997.9       53    SwPowerCap   |====================            |
    2642.943     1222     997.7       53    SwPowerCap   |====================            |
    2693.742     1222     997.7       53    SwPowerCap   |====================            |
    2744.500     1260     997.8       53    SwPowerCap   |=====================           |
    2795.251     1260     997.8       53    SwPowerCap   |=====================           |
    2845.939     1245     998.2       53    SwPowerCap   |====================            |
    2896.700     1245     998.2       53    SwPowerCap   |====================            |
    2947.404     1260     997.8       53    SwPowerCap   |=====================           |
    2998.217     1260     997.8       53    SwPowerCap   |=====================           |
    3049.008     1215     998.2       53    SwPowerCap   |====================            |
    3099.814     1215     998.2       53    SwPowerCap   |====================            |
    3150.625     1252     998.4       53    SwPowerCap   |====================            |
    3201.430     1252     998.4       53    SwPowerCap   |====================            |
    3252.241     1237     997.6       53    SwPowerCap   |====================            |
    3303.057     1237     997.6       53    SwPowerCap   |====================            |
    3353.877     1245     997.2       53    SwPowerCap   |====================            |
    3404.700     1237     997.2       53    SwPowerCap   |====================            |
    3455.515     1237     996.6       53    SwPowerCap   |====================            |
    3506.307     1237     996.6       53    SwPowerCap   |====================            |
    3557.124     1237     996.1       53    SwPowerCap   |====================            |
    3607.934     1267     997.0       53    SwPowerCap   |=====================           |
    3658.744     1267     997.0       53    SwPowerCap   |=====================           |
    3709.543     1237     996.9       53    SwPowerCap   |====================            |
    3760.307     1237     996.9       53    SwPowerCap   |====================            |
    3811.051     1245     996.8       53    SwPowerCap   |====================            |
    3861.819     1245     996.8       53    SwPowerCap   |====================            |
Average Runtime: 1562.12 us
Average Throughput: 1407.72 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 3858.850 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3774 J (avg 978.2 W over window)
SM Clock: avg 1335.3 MHz sd 129.3 MHz min 1237 MHz max 1965 MHz
Power: avg 889.0 W min 244.907 W max 1014.17 W
Temp: avg 51.9 C min 39 C max 53 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.157     1965     244.9       39          none   |================================|
      52.078     1965     282.6       45          none   |================================|
     102.842     1965     282.6       45          none   |================================|
     153.627     1260     366.6       48    SwPowerCap   |=====================           |
     204.404     1260     366.6       48    SwPowerCap   |=====================           |
     255.194     1365     445.5       50    SwPowerCap   |======================          |
     305.997     1365     445.5       50    SwPowerCap   |======================          |
     356.780     1342     525.6       51    SwPowerCap   |======================          |
     407.497     1342     525.6       51    SwPowerCap   |======================          |
     458.260     1357     606.0       52    SwPowerCap   |======================          |
     508.927     1357     606.0       52    SwPowerCap   |======================          |
     559.703     1237     680.1       51    SwPowerCap   |====================            |
     610.415     1237     680.1       51    SwPowerCap   |====================            |
     661.212     1297     751.6       51    SwPowerCap   |=====================           |
     711.996     1297     751.6       51    SwPowerCap   |=====================           |
     762.649     1320     827.2       52    SwPowerCap   |=====================           |
     813.426     1320     827.2       52    SwPowerCap   |=====================           |
     864.158     1320     900.2       52    SwPowerCap   |=====================           |
     914.922     1320     900.2       52    SwPowerCap   |=====================           |
     965.692     1327     974.9       52    SwPowerCap   |======================          |
    1016.476     1327     974.9       52    SwPowerCap   |======================          |
    1067.228     1305    1014.2       52    SwPowerCap   |=====================           |
    1117.978     1305    1014.2       52    SwPowerCap   |=====================           |
    1168.785     1327    1005.6       52    SwPowerCap   |======================          |
    1219.533     1327    1005.6       52    SwPowerCap   |======================          |
    1270.315     1320    1002.7       52    SwPowerCap   |=====================           |
    1321.101     1320    1002.7       52    SwPowerCap   |=====================           |
    1371.885     1305     996.3       52    SwPowerCap   |=====================           |
    1422.626     1305     996.3       52    SwPowerCap   |=====================           |
    1473.412     1305     990.3       52    SwPowerCap   |=====================           |
    1524.085     1305     990.3       52    SwPowerCap   |=====================           |
    1574.872     1320     988.5       52    SwPowerCap   |=====================           |
    1625.649     1320     988.5       52    SwPowerCap   |=====================           |
    1676.451     1305     991.3       52    SwPowerCap   |=====================           |
    1727.101     1305     991.3       52    SwPowerCap   |=====================           |
    1777.885     1305     991.2       52    SwPowerCap   |=====================           |
    1828.534     1305     991.2       52    SwPowerCap   |=====================           |
    1879.392     1305     991.8       52    SwPowerCap   |=====================           |
    1930.009     1305     991.8       52    SwPowerCap   |=====================           |
    1980.894     1305     991.6       52    SwPowerCap   |=====================           |
    2031.534     1305     991.6       52    SwPowerCap   |=====================           |
    2082.375     1305     991.0       53    SwPowerCap   |=====================           |
    2133.027     1305     991.0       53    SwPowerCap   |=====================           |
    2183.915     1320     990.6       53    SwPowerCap   |=====================           |
    2234.557     1320     990.6       53    SwPowerCap   |=====================           |
    2285.442     1305     990.0       53    SwPowerCap   |=====================           |
    2336.079     1305     990.0       53    SwPowerCap   |=====================           |
    2386.910     1305     990.9       53    SwPowerCap   |=====================           |
    2437.539     1305     990.9       53    SwPowerCap   |=====================           |
    2488.347     1305     991.0       53    SwPowerCap   |=====================           |
    2539.028     1305     991.0       53    SwPowerCap   |=====================           |
    2589.854     1305     990.9       53    SwPowerCap   |=====================           |
    2640.633     1305     990.9       53    SwPowerCap   |=====================           |
    2691.450     1305     990.5       53    SwPowerCap   |=====================           |
    2742.083     1305     990.5       53    SwPowerCap   |=====================           |
    2792.863     1305     990.7       53    SwPowerCap   |=====================           |
    2843.501     1305     990.7       53    SwPowerCap   |=====================           |
    2894.274     1305     990.3       53    SwPowerCap   |=====================           |
    2944.987     1305     990.3       53    SwPowerCap   |=====================           |
    2995.742     1305     990.2       53    SwPowerCap   |=====================           |
    3046.508     1305     990.2       53    SwPowerCap   |=====================           |
    3097.245     1305     990.5       53    SwPowerCap   |=====================           |
    3148.090     1305     990.5       53    SwPowerCap   |=====================           |
    3198.859     1320     990.5       53    SwPowerCap   |=====================           |
    3249.627     1320     990.5       53    SwPowerCap   |=====================           |
    3300.418     1305     990.3       53    SwPowerCap   |=====================           |
    3351.231     1305     990.3       53    SwPowerCap   |=====================           |
    3401.965     1305     989.8       53    SwPowerCap   |=====================           |
    3452.762     1305     989.8       53    SwPowerCap   |=====================           |
    3503.444     1305     990.1       53    SwPowerCap   |=====================           |
    3554.238     1305     990.4       53    SwPowerCap   |=====================           |
    3604.988     1305     990.4       53    SwPowerCap   |=====================           |
    3655.801     1305     990.6       53    SwPowerCap   |=====================           |
    3706.593     1305     990.6       53    SwPowerCap   |=====================           |
    3757.257     1305     990.9       53    SwPowerCap   |=====================           |
    3808.033     1305     990.9       53    SwPowerCap   |=====================           |
Average Runtime: 1544.22 us
Average Throughput: 1424.03 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3866.429 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3881 J (avg 1003.8 W over window)
SM Clock: avg 1327.8 MHz sd 130.5 MHz min 1237 MHz max 1965 MHz
Power: avg 889.6 W min 258.075 W max 1022.08 W
Temp: avg 61.7 C min 48 C max 63 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.119     1965     258.1       48          none   |================================|
      51.062     1965     261.4       48          none   |================================|
     101.899     1965     261.4       48          none   |================================|
     152.815     1365     346.9       56    SwPowerCap   |======================          |
     203.594     1365     346.9       56    SwPowerCap   |======================          |
     254.647     1327     431.5       58    SwPowerCap   |======================          |
     305.454     1327     431.5       58    SwPowerCap   |======================          |
     356.389     1327     502.1       60    SwPowerCap   |======================          |
     407.116     1327     502.1       60    SwPowerCap   |======================          |
     458.096     1342     584.9       61    SwPowerCap   |======================          |
     508.863     1342     584.9       61    SwPowerCap   |======================          |
     559.939     1342     661.2       61    SwPowerCap   |======================          |
     610.735     1342     661.2       61    SwPowerCap   |======================          |
     661.792     1237     731.3       62    SwPowerCap   |====================            |
     712.542     1312     731.3       62    SwPowerCap   |=====================           |
     763.573     1312     802.2       61    SwPowerCap   |=====================           |
     814.329     1297     802.2       61    SwPowerCap   |=====================           |
     865.386     1297     861.9       62    SwPowerCap   |=====================           |
     916.132     1297     948.3       62    SwPowerCap   |=====================           |
     967.115     1297     948.3       62    SwPowerCap   |=====================           |
    1017.868     1312    1022.1       62    SwPowerCap   |=====================           |
    1068.859     1312    1022.1       62    SwPowerCap   |=====================           |
    1119.646     1297    1012.6       62    SwPowerCap   |=====================           |
    1170.482     1297    1012.6       62    SwPowerCap   |=====================           |
    1221.347     1305    1006.8       62    SwPowerCap   |=====================           |
    1272.129     1305    1006.8       62    SwPowerCap   |=====================           |
    1322.922     1305    1002.9       63    SwPowerCap   |=====================           |
    1373.734     1305    1002.9       63    SwPowerCap   |=====================           |
    1424.581     1297     998.3       63    SwPowerCap   |=====================           |
    1475.481     1297     998.3       63    SwPowerCap   |=====================           |
    1526.380     1297     994.4       63    SwPowerCap   |=====================           |
    1577.246     1297     994.4       63    SwPowerCap   |=====================           |
    1628.125     1282     992.3       63    SwPowerCap   |=====================           |
    1678.977     1282     992.3       63    SwPowerCap   |=====================           |
    1729.855     1305     996.7       63    SwPowerCap   |=====================           |
    1780.732     1305     996.7       63    SwPowerCap   |=====================           |
    1831.643     1282     997.3       63    SwPowerCap   |=====================           |
    1882.524     1282     997.3       63    SwPowerCap   |=====================           |
    1933.431     1297     997.5       63    SwPowerCap   |=====================           |
    1984.307     1297     997.5       63    SwPowerCap   |=====================           |
    2035.189     1297     996.7       63    SwPowerCap   |=====================           |
    2086.076     1297     996.7       63    SwPowerCap   |=====================           |
    2136.988     1297     995.6       63    SwPowerCap   |=====================           |
    2187.866     1297     995.6       63    SwPowerCap   |=====================           |
    2238.880     1297     997.0       63    SwPowerCap   |=====================           |
    2289.647     1297     997.0       63    SwPowerCap   |=====================           |
    2340.377     1282     997.3       63    SwPowerCap   |=====================           |
    2391.197     1282     997.3       63    SwPowerCap   |=====================           |
    2441.994     1297     997.7       63    SwPowerCap   |=====================           |
    2492.865     1297     997.7       63    SwPowerCap   |=====================           |
    2543.737     1297     997.2       63    SwPowerCap   |=====================           |
    2594.641     1297     997.2       63    SwPowerCap   |=====================           |
    2645.500     1297     997.3       63    SwPowerCap   |=====================           |
    2696.387     1297     997.3       63    SwPowerCap   |=====================           |
    2747.262     1282     997.6       63    SwPowerCap   |=====================           |
    2798.190     1282     997.6       63    SwPowerCap   |=====================           |
    2849.086     1297     997.4       63    SwPowerCap   |=====================           |
    2899.989     1297     997.4       63    SwPowerCap   |=====================           |
    2950.862     1297     997.6       63    SwPowerCap   |=====================           |
    3001.736     1297     997.6       63    SwPowerCap   |=====================           |
    3052.650     1297     997.8       63    SwPowerCap   |=====================           |
    3103.527     1297     997.8       63    SwPowerCap   |=====================           |
    3154.439     1297     997.9       63    SwPowerCap   |=====================           |
    3205.252     1297     997.9       63    SwPowerCap   |=====================           |
    3256.202     1290     997.3       63    SwPowerCap   |=====================           |
    3306.994     1290     997.3       63    SwPowerCap   |=====================           |
    3357.733     1290     997.4       63    SwPowerCap   |=====================           |
    3408.550     1290     997.4       63    SwPowerCap   |=====================           |
    3459.356     1297     997.4       63    SwPowerCap   |=====================           |
    3510.238     1297     997.4       63    SwPowerCap   |=====================           |
    3561.101     1297     997.8       63    SwPowerCap   |=====================           |
    3611.980     1297     997.8       63    SwPowerCap   |=====================           |
    3662.853     1297     998.1       63    SwPowerCap   |=====================           |
    3713.732     1297     998.1       63    SwPowerCap   |=====================           |
    3764.610     1297     997.8       63    SwPowerCap   |=====================           |
    3815.490     1297     997.8       63    SwPowerCap   |=====================           |
Average Runtime: 1552.61 us
Average Throughput: 1416.34 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3815.193 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3763 J (avg 986.6 W over window)
SM Clock: avg 1343.3 MHz sd 105.0 MHz min 1252 MHz max 1965 MHz
Power: avg 885.0 W min 242.295 W max 1004.42 W
Temp: avg 45.2 C min 32 C max 46 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.184     1965     242.3       32          none   |================================|
      52.731     1965     242.3       32          none   |================================|
     103.592     1357     323.8       42    SwPowerCap   |======================          |
     154.460     1357     323.8       42    SwPowerCap   |======================          |
     205.319     1357     403.5       42    SwPowerCap   |======================          |
     256.199     1357     403.5       42    SwPowerCap   |======================          |
     307.065     1380     482.9       44    SwPowerCap   |======================          |
     357.925     1380     482.9       44    SwPowerCap   |======================          |
     408.771     1380     559.2       45    SwPowerCap   |======================          |
     459.556     1380     559.2       45    SwPowerCap   |======================          |
     510.475     1252     635.8       44    SwPowerCap   |====================            |
     561.193     1252     635.8       44    SwPowerCap   |====================            |
     612.064     1335     696.3       45    SwPowerCap   |======================          |
     662.780     1335     696.3       45    SwPowerCap   |======================          |
     713.648     1312     766.8       45    SwPowerCap   |=====================           |
     764.490     1312     766.8       45    SwPowerCap   |=====================           |
     815.266     1312     843.7       45    SwPowerCap   |=====================           |
     866.159     1312     843.7       45    SwPowerCap   |=====================           |
     916.915     1342     928.8       46    SwPowerCap   |======================          |
     967.809     1342     928.8       46    SwPowerCap   |======================          |
    1018.583     1312    1004.4       46    SwPowerCap   |=====================           |
    1069.446     1312    1004.4       46    SwPowerCap   |=====================           |
    1120.338     1312     996.7       46    SwPowerCap   |=====================           |
    1171.168     1312     996.7       46    SwPowerCap   |=====================           |
    1222.031     1312     997.7       46    SwPowerCap   |=====================           |
    1272.892     1312     997.7       46    SwPowerCap   |=====================           |
    1323.790     1327     993.9       46    SwPowerCap   |======================          |
    1374.781     1327     993.9       46    SwPowerCap   |======================          |
    1425.643     1312     989.6       46    SwPowerCap   |=====================           |
    1476.449     1312     989.6       46    SwPowerCap   |=====================           |
    1527.293     1335     985.8       46    SwPowerCap   |======================          |
    1578.062     1335     985.8       46    SwPowerCap   |======================          |
    1628.899     1327     991.8       46    SwPowerCap   |======================          |
    1679.711     1327     991.8       46    SwPowerCap   |======================          |
    1730.567     1327     992.7       46    SwPowerCap   |======================          |
    1781.425     1327     992.7       46    SwPowerCap   |======================          |
    1832.253     1335     994.4       46    SwPowerCap   |======================          |
    1883.113     1335     994.4       46    SwPowerCap   |======================          |
    1933.855     1335     993.4       46    SwPowerCap   |======================          |
    1984.704     1335     993.4       46    SwPowerCap   |======================          |
    2035.534     1312     992.5       46    SwPowerCap   |=====================           |
    2086.406     1312     992.5       46    SwPowerCap   |=====================           |
    2137.310     1335     993.8       46    SwPowerCap   |======================          |
    2188.138     1335     993.8       46    SwPowerCap   |======================          |
    2238.977     1312     992.5       46    SwPowerCap   |=====================           |
    2289.846     1312     992.5       46    SwPowerCap   |=====================           |
    2340.775     1327     992.1       46    SwPowerCap   |======================          |
    2391.793     1327     992.1       46    SwPowerCap   |======================          |
    2442.646     1312     992.4       46    SwPowerCap   |=====================           |
    2493.439     1312     992.4       46    SwPowerCap   |=====================           |
    2544.305     1312     992.1       46    SwPowerCap   |=====================           |
    2595.036     1312     992.1       46    SwPowerCap   |=====================           |
    2645.904     1312     992.1       46    SwPowerCap   |=====================           |
    2696.621     1327     992.3       46    SwPowerCap   |======================          |
    2747.577     1327     992.3       46    SwPowerCap   |======================          |
    2798.282     1327     992.2       46    SwPowerCap   |======================          |
    2849.196     1327     992.2       46    SwPowerCap   |======================          |
    2899.901     1327     992.1       46    SwPowerCap   |======================          |
    2950.768     1327     992.1       46    SwPowerCap   |======================          |
    3001.486     1327     992.5       46    SwPowerCap   |======================          |
    3052.374     1327     992.5       46    SwPowerCap   |======================          |
    3103.167     1327     992.1       46    SwPowerCap   |======================          |
    3154.026     1327     992.1       46    SwPowerCap   |======================          |
    3204.912     1312     992.0       46    SwPowerCap   |=====================           |
    3255.771     1312     992.0       46    SwPowerCap   |=====================           |
    3306.647     1327     991.9       46    SwPowerCap   |======================          |
    3357.515     1327     991.9       46    SwPowerCap   |======================          |
    3408.342     1327     991.8       46    SwPowerCap   |======================          |
    3459.123     1327     991.8       46    SwPowerCap   |======================          |
    3509.986     1312     991.4       46    SwPowerCap   |=====================           |
    3560.739     1312     991.4       46    SwPowerCap   |=====================           |
    3611.618     1335     992.1       46    SwPowerCap   |======================          |
    3662.440     1335     992.1       46    SwPowerCap   |======================          |
    3713.322     1335     992.1       46    SwPowerCap   |======================          |
    3764.169     1335     992.1       46    SwPowerCap   |======================          |
Average Runtime: 1523.5 us
Average Throughput: 1443.4 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Die SMs: 72 / 76, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 72: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 76: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3909.449 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3882 J (avg 993.1 W over window)
SM Clock: avg 1295.9 MHz sd 138.9 MHz min 1162 MHz max 1965 MHz
Power: avg 888.3 W min 254.56 W max 1016.38 W
Temp: avg 52.5 C min 39 C max 54 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.151     1965     254.6       39          none   |================================|
      52.389     1965     269.0       39          none   |================================|
     103.239     1965     269.0       39          none   |================================|
     154.209     1305     359.6       48    SwPowerCap   |=====================           |
     204.905     1305     359.6       48    SwPowerCap   |=====================           |
     255.819     1305     429.3       49    SwPowerCap   |=====================           |
     306.533     1305     429.3       49    SwPowerCap   |=====================           |
     357.364     1342     513.4       51    SwPowerCap   |======================          |
     408.068     1342     513.4       51    SwPowerCap   |======================          |
     458.954     1305     591.9       51    SwPowerCap   |=====================           |
     509.655     1305     591.9       51    SwPowerCap   |=====================           |
     560.508     1162     664.2       51    SwPowerCap   |===================             |
     611.209     1162     664.2       51    SwPowerCap   |===================             |
     662.167     1230     726.3       52    SwPowerCap   |====================            |
     712.824     1230     726.3       52    SwPowerCap   |====================            |
     763.809     1252     797.6       52    SwPowerCap   |====================            |
     814.523     1252     797.6       52    SwPowerCap   |====================            |
     865.466     1260     884.3       52    SwPowerCap   |=====================           |
     916.192     1260     884.3       52    SwPowerCap   |=====================           |
     966.300     1237     957.1       52    SwPowerCap   |====================            |
    1016.957     1237     957.1       52    SwPowerCap   |====================            |
    1067.475     1260    1016.4       53    SwPowerCap   |=====================           |
    1118.195     1260    1016.4       53    SwPowerCap   |=====================           |
    1169.136     1237    1001.0       53    SwPowerCap   |====================            |
    1219.825     1237    1001.0       53    SwPowerCap   |====================            |
    1270.693     1237     998.8       53    SwPowerCap   |====================            |
    1321.357     1237     998.8       53    SwPowerCap   |====================            |
    1372.143     1237     993.8       53    SwPowerCap   |====================            |
    1422.823     1237     993.8       53    SwPowerCap   |====================            |
    1473.609     1237     990.9       53    SwPowerCap   |====================            |
    1524.263     1237     991.3       53    SwPowerCap   |====================            |
    1575.070     1237     991.3       53    SwPowerCap   |====================            |
    1625.751     1237     993.5       53    SwPowerCap   |====================            |
    1676.641     1237     993.5       53    SwPowerCap   |====================            |
    1727.308     1237     994.8       53    SwPowerCap   |====================            |
    1778.172     1237     994.8       53    SwPowerCap   |====================            |
    1828.873     1260     994.6       53    SwPowerCap   |=====================           |
    1879.751     1260     994.6       53    SwPowerCap   |=====================           |
    1930.421     1237     994.4       54    SwPowerCap   |====================            |
    1981.377     1237     994.4       54    SwPowerCap   |====================            |
    2032.070     1260     995.0       54    SwPowerCap   |=====================           |
    2083.000     1260     995.0       54    SwPowerCap   |=====================           |
    2133.689     1260     995.2       54    SwPowerCap   |=====================           |
    2184.561     1260     995.2       54    SwPowerCap   |=====================           |
    2235.283     1237     995.4       54    SwPowerCap   |====================            |
    2286.116     1237     995.4       54    SwPowerCap   |====================            |
    2336.747     1237     995.2       54    SwPowerCap   |====================            |
    2387.529     1237     995.2       54    SwPowerCap   |====================            |
    2438.200     1260     995.9       54    SwPowerCap   |=====================           |
    2488.955     1260     995.9       54    SwPowerCap   |=====================           |
    2539.662     1297     995.8       54    SwPowerCap   |=====================           |
    2590.529     1297     995.8       54    SwPowerCap   |=====================           |
    2641.203     1297     995.7       54    SwPowerCap   |=====================           |
    2692.089     1297     995.7       54    SwPowerCap   |=====================           |
    2742.748     1297     995.5       54    SwPowerCap   |=====================           |
    2793.654     1297     995.5       54    SwPowerCap   |=====================           |
    2844.292     1305     995.8       54    SwPowerCap   |=====================           |
    2895.120     1305     995.8       54    SwPowerCap   |=====================           |
    2945.754     1305     995.3       54    SwPowerCap   |=====================           |
    2996.363     1305     995.3       54    SwPowerCap   |=====================           |
    3047.087     1290     994.9       54    SwPowerCap   |=====================           |
    3097.941     1290     994.9       54    SwPowerCap   |=====================           |
    3148.620     1297     994.9       54    SwPowerCap   |=====================           |
    3199.454     1297     994.9       54    SwPowerCap   |=====================           |
    3250.110     1297     994.8       54    SwPowerCap   |=====================           |
    3300.929     1297     994.8       54    SwPowerCap   |=====================           |
    3351.625     1297     994.7       54    SwPowerCap   |=====================           |
    3402.384     1297     994.7       54    SwPowerCap   |=====================           |
    3453.050     1297     993.8       54    SwPowerCap   |=====================           |
    3503.757     1297     993.8       54    SwPowerCap   |=====================           |
    3554.476     1297     994.1       54    SwPowerCap   |=====================           |
    3605.128     1297     994.1       54    SwPowerCap   |=====================           |
    3655.893     1275     994.0       54    SwPowerCap   |=====================           |
    3706.567     1275     994.0       54    SwPowerCap   |=====================           |
    3757.389     1305     993.6       54    SwPowerCap   |=====================           |
    3808.053     1305     993.6       54    SwPowerCap   |=====================           |
    3858.809     1275     993.4       54    SwPowerCap   |=====================           |
Average Runtime: 1563.45 us
Average Throughput: 1406.52 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 3819.052 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3763 J (avg 985.4 W over window)
SM Clock: avg 1332.3 MHz sd 106.2 MHz min 1275 MHz max 1965 MHz
Power: avg 892.4 W min 261.502 W max 1018.62 W
Temp: avg 58.1 C min 45 C max 60 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.147     1965     261.5       45          none   |================================|
      55.400     1965     261.5       45          none   |================================|
     106.447     1305     353.5       55          none   |=====================           |
     157.172     1305     353.5       55          none   |=====================           |
     208.252     1357     415.3       56    SwPowerCap   |======================          |
     259.052     1357     415.3       56    SwPowerCap   |======================          |
     310.080     1372     498.3       57    SwPowerCap   |======================          |
     360.860     1372     498.3       57    SwPowerCap   |======================          |
     411.902     1357     586.0       57    SwPowerCap   |======================          |
     462.723     1357     586.0       57    SwPowerCap   |======================          |
     513.790     1275     641.5       57    SwPowerCap   |=====================           |
     564.617     1275     641.5       57    SwPowerCap   |=====================           |
     614.710     1297     711.9       57    SwPowerCap   |=====================           |
     665.408     1297     711.9       57    SwPowerCap   |=====================           |
     716.394     1305     787.1       58    SwPowerCap   |=====================           |
     767.124     1305     787.1       58    SwPowerCap   |=====================           |
     818.101     1327     857.9       58    SwPowerCap   |======================          |
     868.848     1327     857.9       58    SwPowerCap   |======================          |
     919.898     1327     933.9       58    SwPowerCap   |======================          |
     970.633     1327     933.9       58    SwPowerCap   |======================          |
    1021.612     1327    1018.6       58    SwPowerCap   |======================          |
    1072.360     1327    1018.6       58    SwPowerCap   |======================          |
    1123.398     1320    1000.6       58    SwPowerCap   |=====================           |
    1174.121     1320    1000.6       58    SwPowerCap   |=====================           |
    1225.132     1320     998.6       59    SwPowerCap   |=====================           |
    1275.876     1320     998.6       59    SwPowerCap   |=====================           |
    1326.842     1305     993.1       59    SwPowerCap   |=====================           |
    1377.538     1305     993.1       59    SwPowerCap   |=====================           |
    1428.543     1320     989.6       59    SwPowerCap   |=====================           |
    1479.283     1320     989.6       59    SwPowerCap   |=====================           |
    1530.316     1305     992.3       59    SwPowerCap   |=====================           |
    1581.217     1305     992.3       59    SwPowerCap   |=====================           |
    1632.211     1305     997.2       59    SwPowerCap   |=====================           |
    1682.917     1305     997.2       59    SwPowerCap   |=====================           |
    1733.798     1305     997.9       59    SwPowerCap   |=====================           |
    1784.549     1305     997.9       59    SwPowerCap   |=====================           |
    1835.561     1305     996.7       59    SwPowerCap   |=====================           |
    1886.303     1305     996.7       59    SwPowerCap   |=====================           |
    1937.389     1320     995.5       59    SwPowerCap   |=====================           |
    1989.158     1320     995.5       59    SwPowerCap   |=====================           |
    2039.230     1327     995.8       59    SwPowerCap   |======================          |
    2089.946     1327     995.8       59    SwPowerCap   |======================          |
    2140.976     1320     996.0       59    SwPowerCap   |=====================           |
    2191.700     1320     996.0       59    SwPowerCap   |=====================           |
    2242.678     1305     995.6       59    SwPowerCap   |=====================           |
    2293.433     1305     995.6       59    SwPowerCap   |=====================           |
    2344.331     1305     996.1       59    SwPowerCap   |=====================           |
    2395.030     1305     996.1       59    SwPowerCap   |=====================           |
    2446.001     1327     996.2       59    SwPowerCap   |======================          |
    2496.671     1327     996.2       59    SwPowerCap   |======================          |
    2547.610     1297     996.7       59    SwPowerCap   |=====================           |
    2598.303     1297     996.7       59    SwPowerCap   |=====================           |
    2649.219     1305     996.6       59    SwPowerCap   |=====================           |
    2699.988     1305     996.6       59    SwPowerCap   |=====================           |
    2750.919     1305     996.9       59    SwPowerCap   |=====================           |
    2801.664     1305     996.9       59    SwPowerCap   |=====================           |
    2852.682     1305     996.9       59    SwPowerCap   |=====================           |
    2903.389     1305     996.9       59    SwPowerCap   |=====================           |
    2954.381     1305     997.1       59    SwPowerCap   |=====================           |
    3005.096     1305     997.1       59    SwPowerCap   |=====================           |
    3056.121     1305     996.7       59    SwPowerCap   |=====================           |
    3106.895     1305     996.3       59    SwPowerCap   |=====================           |
    3157.876     1305     996.3       59    SwPowerCap   |=====================           |
    3208.628     1320     996.6       59    SwPowerCap   |=====================           |
    3259.584     1320     996.6       59    SwPowerCap   |=====================           |
    3310.331     1305     997.0       59    SwPowerCap   |=====================           |
    3361.243     1305     997.0       59    SwPowerCap   |=====================           |
    3412.077     1305     996.8       59    SwPowerCap   |=====================           |
    3462.948     1305     996.8       59    SwPowerCap   |=====================           |
    3513.857     1320     996.8       59    SwPowerCap   |=====================           |
    3564.702     1320     996.8       59    SwPowerCap   |=====================           |
    3615.745     1305     996.7       59    SwPowerCap   |=====================           |
    3666.538     1305     996.7       59    SwPowerCap   |=====================           |
    3717.416     1327     996.9       60    SwPowerCap   |======================          |
    3768.153     1327     996.9       60    SwPowerCap   |======================          |
Average Runtime: 1528.74 us
Average Throughput: 1438.45 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Die SMs: 74 / 74, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 74: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3865.609 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3845 J (avg 994.8 W over window)
SM Clock: avg 1337.9 MHz sd 138.2 MHz min 1215 MHz max 1965 MHz
Power: avg 885.5 W min 247.481 W max 1017.38 W
Temp: avg 52.5 C min 38 C max 55 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.135     1965     247.5       39          none   |================================|
      52.006     1965     247.5       39          none   |================================|
     102.850     1867     297.7       38          none   |==============================  |
     153.736     1867     297.7       38          none   |==============================  |
     204.578     1305     379.8       47    SwPowerCap   |=====================           |
     255.463     1305     379.8       47    SwPowerCap   |=====================           |
     306.351     1350     459.7       49    SwPowerCap   |======================          |
     357.191     1350     459.7       49    SwPowerCap   |======================          |
     408.060     1327     541.7       50    SwPowerCap   |======================          |
     458.898     1305     541.7       50    SwPowerCap   |=====================           |
     509.670     1305     615.8       51    SwPowerCap   |=====================           |
     560.667     1215     615.8       51    SwPowerCap   |====================            |
     611.556     1215     680.3       52    SwPowerCap   |====================            |
     662.299     1312     763.2       52    SwPowerCap   |=====================           |
     713.073     1312     763.2       52    SwPowerCap   |=====================           |
     763.736     1312     840.0       53    SwPowerCap   |=====================           |
     814.523     1312     840.0       53    SwPowerCap   |=====================           |
     865.303     1312     900.2       52    SwPowerCap   |=====================           |
     916.075     1312     900.2       52    SwPowerCap   |=====================           |
     966.879     1290     972.6       53    SwPowerCap   |=====================           |
    1017.968     1290     972.6       53    SwPowerCap   |=====================           |
    1068.796     1275    1017.4       53    SwPowerCap   |=====================           |
    1119.580     1275    1017.4       53    SwPowerCap   |=====================           |
    1170.423     1275    1003.6       53    SwPowerCap   |=====================           |
    1221.151     1275    1003.6       53    SwPowerCap   |=====================           |
    1271.999     1320     999.6       53    SwPowerCap   |=====================           |
    1322.802     1320     999.6       53    SwPowerCap   |=====================           |
    1373.588     1305     994.9       53    SwPowerCap   |=====================           |
    1424.312     1305     994.9       53    SwPowerCap   |=====================           |
    1475.114     1305     990.7       54    SwPowerCap   |=====================           |
    1525.822     1305     990.7       54    SwPowerCap   |=====================           |
    1576.458     1305     990.9       54    SwPowerCap   |=====================           |
    1627.247     1305     990.9       54    SwPowerCap   |=====================           |
    1678.139     1305     991.4       54    SwPowerCap   |=====================           |
    1728.856     1305     991.4       54    SwPowerCap   |=====================           |
    1779.801     1327     988.3       54    SwPowerCap   |======================          |
    1830.506     1327     988.3       54    SwPowerCap   |======================          |
    1881.521     1305     989.3       54    SwPowerCap   |=====================           |
    1932.230     1305     989.3       54    SwPowerCap   |=====================           |
    1983.254     1305     989.3       54    SwPowerCap   |=====================           |
    2034.327     1305     989.3       54    SwPowerCap   |=====================           |
    2085.336     1327     988.1       54    SwPowerCap   |======================          |
    2136.058     1327     988.1       54    SwPowerCap   |======================          |
    2187.062     1305     988.9       54    SwPowerCap   |=====================           |
    2237.791     1305     988.9       54    SwPowerCap   |=====================           |
    2288.736     1305     989.6       54    SwPowerCap   |=====================           |
    2339.438     1305     989.6       54    SwPowerCap   |=====================           |
    2390.341     1305     988.6       54    SwPowerCap   |=====================           |
    2441.045     1305     988.6       54    SwPowerCap   |=====================           |
    2491.933     1327     988.7       54    SwPowerCap   |======================          |
    2542.674     1327     988.7       54    SwPowerCap   |======================          |
    2593.612     1327     988.7       54    SwPowerCap   |======================          |
    2644.463     1327     988.7       54    SwPowerCap   |======================          |
    2695.317     1305     989.3       54    SwPowerCap   |=====================           |
    2745.968     1305     989.3       54    SwPowerCap   |=====================           |
    2796.892     1327     990.1       54    SwPowerCap   |======================          |
    2847.606     1327     990.1       54    SwPowerCap   |======================          |
    2898.596     1305     990.2       54    SwPowerCap   |=====================           |
    2949.278     1305     990.2       54    SwPowerCap   |=====================           |
    3000.298     1305     989.5       54    SwPowerCap   |=====================           |
    3051.011     1305     989.5       54    SwPowerCap   |=====================           |
    3102.044     1305     991.6       54    SwPowerCap   |=====================           |
    3152.743     1305     991.6       54    SwPowerCap   |=====================           |
    3204.058     1297     992.5       54    SwPowerCap   |=====================           |
    3256.199     1297     992.5       54    SwPowerCap   |=====================           |
    3307.017     1305     992.4       54    SwPowerCap   |=====================           |
    3357.667     1305     992.4       54    SwPowerCap   |=====================           |
    3408.578     1305     992.7       54    SwPowerCap   |=====================           |
    3459.240     1305     992.7       54    SwPowerCap   |=====================           |
    3510.123     1305     993.0       54    SwPowerCap   |=====================           |
    3560.801     1305     993.0       54    SwPowerCap   |=====================           |
    3611.677     1305     993.0       55    SwPowerCap   |=====================           |
    3662.381     1305     993.0       55    SwPowerCap   |=====================           |
    3713.190     1305     992.5       55    SwPowerCap   |=====================           |
    3763.993     1305     991.9       55    SwPowerCap   |=====================           |
    3814.812     1305     991.9       55    SwPowerCap   |=====================           |
Average Runtime: 1534.92 us
Average Throughput: 1432.66 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3855.158 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3840 J (avg 996.2 W over window)
SM Clock: avg 1350.9 MHz sd 126.0 MHz min 1260 MHz max 1965 MHz
Power: avg 884.9 W min 256.566 W max 1008.11 W
Temp: avg 55.8 C min 42 C max 57 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.301     1965     256.6       42          none   |================================|
      51.315     1965     266.0       48          none   |================================|
     102.063     1965     266.0       48          none   |================================|
     152.946     1342     351.2       51          none   |======================          |
     203.622     1342     351.2       51          none   |======================          |
     253.961     1350     430.0       52    SwPowerCap   |======================          |
     304.612     1350     430.0       52    SwPowerCap   |======================          |
     355.530     1365     510.0       54    SwPowerCap   |======================          |
     406.043     1365     510.0       54    SwPowerCap   |======================          |
     456.461     1365     589.3       55    SwPowerCap   |======================          |
     506.958     1365     589.3       55    SwPowerCap   |======================          |
     557.649     1260     662.1       54    SwPowerCap   |=====================           |
     608.285     1260     662.1       54    SwPowerCap   |=====================           |
     659.257     1335     732.7       55    SwPowerCap   |======================          |
     710.003     1335     732.7       55    SwPowerCap   |======================          |
     760.643     1290     793.4       55    SwPowerCap   |=====================           |
     810.985     1290     793.4       55    SwPowerCap   |=====================           |
     861.751     1342     865.0       56    SwPowerCap   |======================          |
     912.791     1342     865.0       56    SwPowerCap   |======================          |
     963.169     1320     949.3       56    SwPowerCap   |=====================           |
    1013.893     1320     949.3       56    SwPowerCap   |=====================           |
    1064.526     1335    1008.1       56    SwPowerCap   |======================          |
    1114.699     1335    1008.1       56    SwPowerCap   |======================          |
    1165.466     1342    1000.0       56    SwPowerCap   |======================          |
    1216.165     1320    1000.0       56    SwPowerCap   |=====================           |
    1266.769     1320     997.9       56    SwPowerCap   |=====================           |
    1317.442     1342     997.9       56    SwPowerCap   |======================          |
    1367.546     1342     993.7       57    SwPowerCap   |======================          |
    1418.026     1335     985.3       57    SwPowerCap   |======================          |
    1468.601     1335     985.3       57    SwPowerCap   |======================          |
    1518.725     1320     984.9       57    SwPowerCap   |=====================           |
    1569.372     1320     984.9       57    SwPowerCap   |=====================           |
    1620.050     1342     989.3       57    SwPowerCap   |======================          |
    1670.516     1342     989.3       57    SwPowerCap   |======================          |
    1721.085     1335     990.6       57    SwPowerCap   |======================          |
    1771.758     1335     990.6       57    SwPowerCap   |======================          |
    1822.366     1320     992.1       57    SwPowerCap   |=====================           |
    1872.682     1320     992.1       57    SwPowerCap   |=====================           |
    1923.708     1342     993.9       57    SwPowerCap   |======================          |
    1974.201     1342     993.9       57    SwPowerCap   |======================          |
    2025.015     1342     993.8       57    SwPowerCap   |======================          |
    2075.733     1342     993.8       57    SwPowerCap   |======================          |
    2126.762     1320     993.5       57    SwPowerCap   |=====================           |
    2177.099     1320     993.5       57    SwPowerCap   |=====================           |
    2227.722     1320     994.3       57    SwPowerCap   |=====================           |
    2278.366     1320     994.3       57    SwPowerCap   |=====================           |
    2328.474     1335     993.5       57    SwPowerCap   |======================          |
    2379.229     1335     993.5       57    SwPowerCap   |======================          |
    2430.726     1305     993.9       57    SwPowerCap   |=====================           |
    2481.239     1305     993.9       57    SwPowerCap   |=====================           |
    2531.497     1305     994.4       57    SwPowerCap   |=====================           |
    2582.125     1305     994.4       57    SwPowerCap   |=====================           |
    2632.793     1327     995.1       57    SwPowerCap   |======================          |
    2683.544     1327     995.1       57    SwPowerCap   |======================          |
    2733.653     1320     995.2       57    SwPowerCap   |=====================           |
    2784.315     1320     995.2       57    SwPowerCap   |=====================           |
    2834.681     1320     994.3       57    SwPowerCap   |=====================           |
    2885.296     1320     994.3       57    SwPowerCap   |=====================           |
    2935.368     1327     993.9       57    SwPowerCap   |======================          |
    2985.852     1327     993.9       57    SwPowerCap   |======================          |
    3036.441     1320     994.6       57    SwPowerCap   |=====================           |
    3086.757     1320     994.6       57    SwPowerCap   |=====================           |
    3137.253     1342     994.7       57    SwPowerCap   |======================          |
    3187.972     1342     994.7       57    SwPowerCap   |======================          |
    3238.091     1305     994.9       57    SwPowerCap   |=====================           |
    3288.722     1305     994.9       57    SwPowerCap   |=====================           |
    3339.040     1312     995.9       57    SwPowerCap   |=====================           |
    3389.723     1312     995.9       57    SwPowerCap   |=====================           |
    3439.912     1327     996.8       57    SwPowerCap   |======================          |
    3490.493     1327     996.8       57    SwPowerCap   |======================          |
    3552.404     1320     997.1       57    SwPowerCap   |=====================           |
    3603.191     1320     997.1       57    SwPowerCap   |=====================           |
    3653.543     1305     996.8       57    SwPowerCap   |=====================           |
    3703.867     1305     996.8       57    SwPowerCap   |=====================           |
    3754.323     1305     996.9       57    SwPowerCap   |=====================           |
    3804.777     1305     996.9       57    SwPowerCap   |=====================           |
Average Runtime: 1548.66 us
Average Throughput: 1419.95 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Die SMs: 76 / 72, task rows: 16 / 16
Allocated device memory
Initialized device memory
cuBLASLt M 8192 SMs 76: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
cuBLASLt M 8192 SMs 72: algo 66, tile 23, stages 35, cluster shape 3, split-k 1
Window: 3867.953 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3803 J (avg 983.4 W over window)
SM Clock: avg 1273.4 MHz sd 163.7 MHz min 1170 MHz max 1965 MHz
Power: avg 881.5 W min 255.313 W max 1004.4 W
Temp: avg 55.9 C min 43 C max 58 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.151     1965     255.3       43          none   |================================|
      51.906     1965     255.3       43          none   |================================|
     102.666     1965     318.1       43          none   |================================|
     153.599     1965     318.1       43          none   |================================|
     204.387     1192     378.5       52    SwPowerCap   |===================             |
     255.414     1192     378.5       52    SwPowerCap   |===================             |
     306.185     1237     472.0       53    SwPowerCap   |====================            |
     357.216     1237     472.0       53    SwPowerCap   |====================            |
     408.001     1252     550.1       55    SwPowerCap   |====================            |
     459.056     1252     550.1       55    SwPowerCap   |====================            |
     509.807     1170     619.1       55    SwPowerCap   |===================             |
     560.810     1170     619.1       55    SwPowerCap   |===================             |
     611.572     1200     686.9       55    SwPowerCap   |====================            |
     661.617     1200     686.9       55    SwPowerCap   |====================            |
     712.410     1215     767.5       56    SwPowerCap   |====================            |
     763.468     1245     767.5       56    SwPowerCap   |====================            |
     814.259     1245     825.5       56    SwPowerCap   |====================            |
     865.359     1252     825.5       56    SwPowerCap   |====================            |
     916.121     1252     913.2       56    SwPowerCap   |====================            |
     967.223     1245     986.2       56    SwPowerCap   |====================            |
    1018.010     1245     986.2       56    SwPowerCap   |====================            |
    1069.039     1245    1004.4       57    SwPowerCap   |====================            |
    1119.808     1245    1004.4       57    SwPowerCap   |====================            |
    1170.762     1237     996.7       57    SwPowerCap   |====================            |
    1221.537     1237     996.7       57    SwPowerCap   |====================            |
    1272.544     1245     994.0       57    SwPowerCap   |====================            |
    1323.327     1245     994.0       57    SwPowerCap   |====================            |
    1374.333     1237     985.3       57    SwPowerCap   |====================            |
    1425.305     1237     985.3       57    SwPowerCap   |====================            |
    1476.204     1245     981.1       57    SwPowerCap   |====================            |
    1526.934     1245     981.1       57    SwPowerCap   |====================            |
    1577.961     1237     987.0       57    SwPowerCap   |====================            |
    1628.739     1237     987.0       57    SwPowerCap   |====================            |
    1679.804     1237     988.1       57    SwPowerCap   |====================            |
    1730.570     1237     988.1       57    SwPowerCap   |====================            |
    1781.573     1245     990.0       57    SwPowerCap   |====================            |
    1832.330     1245     990.0       57    SwPowerCap   |====================            |
    1883.289     1237     990.1       57    SwPowerCap   |====================            |
    1934.153     1237     990.1       57    SwPowerCap   |====================            |
    1985.084     1237     989.4       57    SwPowerCap   |====================            |
    2035.991     1237     989.4       57    SwPowerCap   |====================            |
    2086.803     1237     988.2       57    SwPowerCap   |====================            |
    2137.708     1237     988.2       57    SwPowerCap   |====================            |
    2188.434     1237     988.0       57    SwPowerCap   |====================            |
    2239.337     1237     988.0       57    SwPowerCap   |====================            |
    2290.210     1237     988.4       57    SwPowerCap   |====================            |
    2341.064     1237     988.4       57    SwPowerCap   |====================            |
    2391.932     1237     989.0       57    SwPowerCap   |====================            |
    2442.810     1237     989.0       57    SwPowerCap   |====================            |
    2493.753     1237     989.4       57    SwPowerCap   |====================            |
    2544.593     1237     989.4       57    SwPowerCap   |====================            |
    2595.549     1237     987.3       57    SwPowerCap   |====================            |
    2646.448     1237     987.3       57    SwPowerCap   |====================            |
    2697.305     1237     987.6       57    SwPowerCap   |====================            |
    2748.219     1237     987.6       57    SwPowerCap   |====================            |
    2800.168     1237     986.9       57    SwPowerCap   |====================            |
    2851.078     1237     986.9       57    SwPowerCap   |====================            |
    2901.992     1237     986.3       57    SwPowerCap   |====================            |
    2952.920     1237     986.3       57    SwPowerCap   |====================            |
    3003.866     1237     986.7       57    SwPowerCap   |====================            |
    3054.806     1237     986.7       57    SwPowerCap   |====================            |
    3105.659     1237     986.3       57    SwPowerCap   |====================            |
    3156.566     1237     986.3       57    SwPowerCap   |====================            |
    3207.315     1237     986.4       58    SwPowerCap   |====================            |
    3258.215     1237     986.4       58    SwPowerCap   |====================            |
    3309.073     1245     986.5       57    SwPowerCap   |====================            |
    3359.913     1245     986.5       57    SwPowerCap   |====================            |
    3410.743     1237     986.4       58    SwPowerCap   |====================            |
    3461.724     1237     986.4       58    SwPowerCap   |====================            |
    3512.514     1237     986.5       57    SwPowerCap   |====================            |
    3563.446     1237     986.5       57    SwPowerCap   |====================            |
    3614.187     1237     986.5       58    SwPowerCap   |====================            |
    3665.196     1237     986.5       58    SwPowerCap   |====================            |
    3715.938     1237     986.5       58    SwPowerCap   |====================            |
    3767.004     1237     986.5       58    SwPowerCap   |====================            |
    3817.809     1237     987.0       58    SwPowerCap   |====================            |
Average Runtime: 1552.2 us
Average Throughput: 1416.71 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Die SMs: 70 / 78, task rows: 15 / 17
Allocated device memory
Initialized device memory
cuBLASLt M 7680 SMs 70: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
cuBLASLt M 8704 SMs 78: algo 66, tile 23, stages 35, cluster shape 6, split-k 1
Window: 3917.496 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3856 J (avg 984.5 W over window)
SM Clock: avg 1270.0 MHz sd 145.6 MHz min 1095 MHz max 1965 MHz
Power: avg 891.8 W min 259.161 W max 1016.96 W
Temp: avg 53.6 C min 39 C max 55 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.132     1965     259.2       39          none   |================================|
      51.577     1965     302.0       48          none   |================================|
     102.391     1965     302.0       48          none   |================================|
     153.279     1305     381.9       49    SwPowerCap   |=====================           |
     204.026     1305     381.9       49    SwPowerCap   |=====================           |
     254.993     1305     445.5       50    SwPowerCap   |=====================           |
     305.729     1305     445.5       50    SwPowerCap   |=====================           |
     356.749     1305     511.7       51    SwPowerCap   |=====================           |
     407.487     1305     511.7       51    SwPowerCap   |=====================           |
     458.415     1320     598.6       53    SwPowerCap   |=====================           |
     509.151     1320     598.6       53    SwPowerCap   |=====================           |
     560.030     1095     673.8       52    SwPowerCap   |==================              |
     610.767     1095     673.8       52    SwPowerCap   |==================              |
     661.750     1237     747.9       52    SwPowerCap   |====================            |
     712.543     1237     747.9       52    SwPowerCap   |====================            |
     763.572     1192     816.7       53    SwPowerCap   |===================             |
     814.272     1192     816.7       53    SwPowerCap   |===================             |
     865.155     1207     904.5       53    SwPowerCap   |====================            |
     915.868     1207     904.5       53    SwPowerCap   |====================            |
     966.817     1200     963.7       53    SwPowerCap   |====================            |
    1017.516     1200     963.7       53    SwPowerCap   |====================            |
    1068.548     1245    1017.0       54    SwPowerCap   |====================            |
    1119.272     1245    1017.0       54    SwPowerCap   |====================            |
    1170.284     1192    1001.9       54    SwPowerCap   |===================             |
    1221.032     1192    1001.9       54    SwPowerCap   |===================             |
    1272.080     1215    1001.3       54    SwPowerCap   |====================            |
    1322.820     1215    1001.3       54    SwPowerCap   |====================            |
    1373.827     1192     998.2       54    SwPowerCap   |===================             |
    1424.569     1192     998.2       54    SwPowerCap   |===================             |
    1476.541     1222     990.7       54    SwPowerCap   |====================            |
    1527.272     1222     990.7       54    SwPowerCap   |====================            |
    1578.278     1222     987.8       54    SwPowerCap   |====================            |
    1629.026     1222     987.8       54    SwPowerCap   |====================            |
    1680.028     1222     990.7       54    SwPowerCap   |====================            |
    1730.752     1222     990.7       54    SwPowerCap   |====================            |
    1781.698     1237     992.8       54    SwPowerCap   |====================            |
    1832.423     1237     992.8       54    SwPowerCap   |====================            |
    1883.362     1237     992.9       54    SwPowerCap   |====================            |
    1934.105     1237     992.9       54    SwPowerCap   |====================            |
    1985.025     1275     992.1       54    SwPowerCap   |=====================           |
    2035.758     1275     992.1       54    SwPowerCap   |=====================           |
    2086.812     1237     993.0       54    SwPowerCap   |====================            |
    2137.514     1237     993.0       54    SwPowerCap   |====================            |
    2188.520     1290     993.2       55    SwPowerCap   |=====================           |
    2239.267     1290     993.2       55    SwPowerCap   |=====================           |
    2290.267     1237     994.2       55    SwPowerCap   |====================            |
    2341.034     1237     994.2       55    SwPowerCap   |====================            |
    2392.027     1237     994.2       55    SwPowerCap   |====================            |
    2442.766     1237     994.2       55    SwPowerCap   |====================            |
    2493.728     1237     995.6       55    SwPowerCap   |====================            |
    2544.494     1237     995.6       55    SwPowerCap   |====================            |
    2595.409     1237     995.7       55    SwPowerCap   |====================            |
    2646.148     1237     995.7       55    SwPowerCap   |====================            |
    2697.025     1237     996.0       55    SwPowerCap   |====================            |
    2747.772     1237     996.0       55    SwPowerCap   |====================            |
    2798.589     1237     994.3       55    SwPowerCap   |====================            |
    2849.393     1237     993.9       55    SwPowerCap   |====================            |
    2900.164     1237     993.9       55    SwPowerCap   |====================            |
    2951.023     1237     994.0       55    SwPowerCap   |====================            |
    3001.856     1237     994.0       55    SwPowerCap   |====================            |
    3052.725     1275     993.8       55    SwPowerCap   |=====================           |
    3103.614     1275     993.8       55    SwPowerCap   |=====================           |
    3154.497     1237     993.7       55    SwPowerCap   |====================            |
    3205.407     1237     993.7       55    SwPowerCap   |====================            |
    3256.273     1275     992.5       55    SwPowerCap   |=====================           |
    3307.145     1275     992.5       55    SwPowerCap   |=====================           |
    3358.027     1275     993.2       55    SwPowerCap   |=====================           |
    3408.918     1275     993.2       55    SwPowerCap   |=====================           |
    3459.720     1237     993.1       55    SwPowerCap   |====================            |
    3510.641     1237     993.1       55    SwPowerCap   |====================            |
    3561.569     1275     993.0       55    SwPowerCap   |=====================           |
    3612.477     1275     993.0       55    SwPowerCap   |=====================           |
    3663.302     1290     993.6       55    SwPowerCap   |=====================           |
    3714.147     1290     993.6       55    SwPowerCap   |=====================           |
    3765.024     1237     994.6       55    SwPowerCap   |====================            |
    3815.872     1237     994.6       55    SwPowerCap   |====================            |
    3866.734     1237     995.4       55    SwPowerCap   |====================            |
Average Runtime: 1562.27 us
Average Throughput: 1407.58 TFLOP/s
```

</details>
