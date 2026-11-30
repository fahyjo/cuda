# cuBLASLt bf16 GEMM Sample

## Square Shapes

### 2048x2048x2048

<details>
<summary>10 runs</summary>

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 336.829 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 348 J (avg 1033.5 W over window)
SM Clock: avg 1717.2 MHz sd 117.0 MHz min 1627 MHz max 1965 MHz
Power: avg 346.6 W min 249.225 W max 461.973 W
Temp: avg 40.2 C min 35 C max 46 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.259     1965     249.2       35          none   |================================|
      82.556     1717     302.7       35          none   |============================    |
     132.625     1717     302.7       35          none   |============================    |
     183.680     1627     381.6       45    SwPowerCap   |==========================      |
     234.747     1627     381.6       45    SwPowerCap   |==========================      |
     285.801     1650     462.0       46    SwPowerCap   |===========================     |
Average Runtime: 15.3577 us
Average Throughput: 1118.65 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 317.100 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 343 J (avg 1084.6 W over window)
SM Clock: avg 1809.7 MHz sd 132.2 MHz min 1642 MHz max 1965 MHz
Power: avg 315.5 W min 232.488 W max 405.298 W
Temp: avg 38.7 C min 32 C max 43 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.283     1965     232.5       32          none   |================================|
      63.782     1965     232.5       32          none   |================================|
     114.723     1822     308.6       41          none   |==============================  |
     165.010     1822     308.6       41          none   |==============================  |
     215.849     1642     405.3       43    SwPowerCap   |===========================     |
     266.013     1642     405.3       43    SwPowerCap   |===========================     |
Average Runtime: 15.4213 us
Average Throughput: 1114.03 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 319.183 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 349 J (avg 1095.3 W over window)
SM Clock: avg 1754.7 MHz sd 149.9 MHz min 1627 MHz max 1965 MHz
Power: avg 333.8 W min 253.023 W max 419.227 W
Temp: avg 50.0 C min 43 C max 54 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.297     1965     253.0       43          none   |================================|
      64.196     1965     253.0       43          none   |================================|
     115.356     1672     329.0       53          none   |===========================     |
     166.417     1672     329.0       53          none   |===========================     |
     216.655     1627     419.2       54    SwPowerCap   |==========================      |
     267.762     1627     419.2       54    SwPowerCap   |==========================      |
Average Runtime: 15.6052 us
Average Throughput: 1100.9 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 312.549 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 284 J (avg 910.0 W over window)
SM Clock: avg 1732.3 MHz sd 164.8 MHz min 1605 MHz max 1965 MHz
Power: avg 303.7 W min 214.401 W max 391.662 W
Temp: avg 31.7 C min 25 C max 36 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.171     1965     214.4       25          none   |================================|
      59.470     1965     214.4       25          none   |================================|
     110.250     1605     305.1       34    SwPowerCap   |==========================      |
     160.533     1605     305.1       34    SwPowerCap   |==========================      |
     211.420     1627     391.7       36    SwPowerCap   |==========================      |
     261.502     1627     391.7       36    SwPowerCap   |==========================      |
Average Runtime: 15.3407 us
Average Throughput: 1119.89 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 314.078 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 285 J (avg 907.6 W over window)
SM Clock: avg 1786.0 MHz sd 179.3 MHz min 1597 MHz max 1965 MHz
Power: avg 301.5 W min 228.046 W max 423.605 W
Temp: avg 31.7 C min 27 C max 37 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.231     1965     228.0       27          none   |================================|
      61.236     1965     252.4       27          none   |================================|
     111.658     1965     252.4       27          none   |================================|
     162.500     1597     326.2       36    SwPowerCap   |==========================      |
     212.734     1597     326.2       36    SwPowerCap   |==========================      |
     263.568     1627     423.6       37    SwPowerCap   |==========================      |
Average Runtime: 15.6126 us
Average Throughput: 1100.39 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 331.852 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 340 J (avg 1025.3 W over window)
SM Clock: avg 1788.5 MHz sd 177.1 MHz min 1597 MHz max 1965 MHz
Power: avg 337.0 W min 244.465 W max 448.061 W
Temp: avg 40.7 C min 36 C max 46 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.217     1965     244.5       36          none   |================================|
      78.335     1965     293.8       36          none   |================================|
     128.653     1965     293.8       36          none   |================================|
     179.487     1597     371.1       45    SwPowerCap   |==========================      |
     229.677     1597     371.1       45    SwPowerCap   |==========================      |
     280.533     1642     448.1       46    SwPowerCap   |===========================     |
Average Runtime: 15.3755 us
Average Throughput: 1117.35 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 309.969 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 292 J (avg 942.1 W over window)
SM Clock: avg 1792.3 MHz sd 172.8 MHz min 1612 MHz max 1965 MHz
Power: avg 298.1 W min 222.859 W max 419.399 W
Temp: avg 35.3 C min 31 C max 41 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.163     1965     222.9       31          none   |================================|
      55.191     1965     240.5       31          none   |================================|
     106.189     1965     240.5       31          none   |================================|
     156.994     1612     332.8       39    SwPowerCap   |==========================      |
     207.909     1612     332.8       39    SwPowerCap   |==========================      |
     258.820     1635     419.4       41    SwPowerCap   |===========================     |
Average Runtime: 15.5779 us
Average Throughput: 1102.84 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 307.908 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 308 J (avg 1001.6 W over window)
SM Clock: avg 1772.3 MHz sd 143.7 MHz min 1620 MHz max 1965 MHz
Power: avg 289.1 W min 216.755 W max 367.856 W
Temp: avg 33.0 C min 30 C max 39 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.221     1965     216.8       30          none   |================================|
      54.608     1965     216.8       30          none   |================================|
     105.368     1732     282.8       30          none   |============================    |
     155.597     1732     282.8       30          none   |============================    |
     206.373     1620     367.9       39    SwPowerCap   |==========================      |
     256.901     1620     367.9       39    SwPowerCap   |==========================      |
Average Runtime: 15.5242 us
Average Throughput: 1106.65 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 308.932 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 268 J (avg 868.1 W over window)
SM Clock: avg 1816.2 MHz sd 148.9 MHz min 1665 MHz max 1965 MHz
Power: avg 288.4 W min 211.034 W max 409.315 W
Temp: avg 41.2 C min 36 C max 47 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.182     1965     211.0       36          none   |================================|
      55.724     1965     232.2       36          none   |================================|
     106.032     1965     232.2       36          none   |================================|
     156.967     1665     322.7       46          none   |===========================     |
     207.352     1665     322.7       46          none   |===========================     |
     258.312     1672     409.3       47    SwPowerCap   |===========================     |
Average Runtime: 15.1296 us
Average Throughput: 1135.51 TFLOP/s
```

```
Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Window: 306.927 ms (6 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 341 J (avg 1112.3 W over window)
SM Clock: avg 1791.0 MHz sd 174.1 MHz min 1612 MHz max 1965 MHz
Power: avg 278.9 W min 210.444 W max 399 W
Temp: avg 33.8 C min 29 C max 40 C
Throttle: SwPowerCap

Trace (6 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.218     1965     210.4       29          none   |================================|
      53.208     1965     217.9       29          none   |================================|
     103.938     1965     217.9       29          none   |================================|
     154.146     1612     314.2       38    SwPowerCap   |==========================      |
     204.923     1612     314.2       38    SwPowerCap   |==========================      |
     256.013     1627     399.0       40    SwPowerCap   |==========================      |
Average Runtime: 15.5206 us
Average Throughput: 1106.91 TFLOP/s
```

</details>

### 4096x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2140.099 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2142 J (avg 1001.0 W over window)
SM Clock: avg 1475.3 MHz sd 159.4 MHz min 1395 MHz max 1965 MHz
Power: avg 812.5 W min 245.81 W max 1019.29 W
Temp: avg 47.5 C min 34 C max 50 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.655     1965     245.8       34          none   |================================|
      62.651     1965     255.5       34          none   |================================|
     112.783     1965     361.0       44          none   |================================|
     162.901     1965     361.0       44          none   |================================|
     213.011     1432     436.1       44    SwPowerCap   |=======================         |
     263.263     1432     436.1       44    SwPowerCap   |=======================         |
     314.373     1447     513.7       46    SwPowerCap   |========================        |
     364.478     1447     513.7       46    SwPowerCap   |========================        |
     414.617     1447     589.4       47    SwPowerCap   |========================        |
     465.480     1447     589.4       47    SwPowerCap   |========================        |
     516.585     1447     663.4       47    SwPowerCap   |========================        |
     567.555     1447     663.4       47    SwPowerCap   |========================        |
     618.676     1395     732.4       47    SwPowerCap   |=======================         |
     668.787     1395     732.4       47    SwPowerCap   |=======================         |
     719.839     1410     805.5       48    SwPowerCap   |=======================         |
     770.866     1410     805.5       48    SwPowerCap   |=======================         |
     821.982     1417     877.7       48    SwPowerCap   |=======================         |
     872.968     1417     877.7       48    SwPowerCap   |=======================         |
     923.916     1417     950.1       48    SwPowerCap   |=======================         |
     974.770     1417     950.1       48    SwPowerCap   |=======================         |
    1025.753     1432    1019.3       49    SwPowerCap   |=======================         |
    1076.531     1432    1019.3       49    SwPowerCap   |=======================         |
    1127.668     1417     996.0       49    SwPowerCap   |=======================         |
    1178.502     1417     996.0       49    SwPowerCap   |=======================         |
    1228.811     1417     991.4       49    SwPowerCap   |=======================         |
    1279.605     1417     991.4       49    SwPowerCap   |=======================         |
    1329.839     1417     985.0       49    SwPowerCap   |=======================         |
    1380.681     1417     985.0       49    SwPowerCap   |=======================         |
    1430.945     1417     982.1       49    SwPowerCap   |=======================         |
    1481.909     1417     982.1       49    SwPowerCap   |=======================         |
    1532.187     1417     979.3       49    SwPowerCap   |=======================         |
    1583.063     1417     979.3       49    SwPowerCap   |=======================         |
    1633.302     1417     984.5       50    SwPowerCap   |=======================         |
    1684.250     1417     984.5       50    SwPowerCap   |=======================         |
    1734.530     1432     986.0       50    SwPowerCap   |=======================         |
    1785.393     1432     986.0       50    SwPowerCap   |=======================         |
    1835.837     1417     986.7       50    SwPowerCap   |=======================         |
    1886.779     1417     986.7       50    SwPowerCap   |=======================         |
    1937.194     1425     986.2       50    SwPowerCap   |=======================         |
    1988.025     1425     986.2       50    SwPowerCap   |=======================         |
    2038.740     1432     985.5       50    SwPowerCap   |=======================         |
    2089.544     1432     985.5       50    SwPowerCap   |=======================         |
Average Runtime: 107.902 us
Average Throughput: 1273.74 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2141.737 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2080 J (avg 971.6 W over window)
SM Clock: avg 1450.1 MHz sd 147.3 MHz min 1350 MHz max 1965 MHz
Power: avg 799.6 W min 256.699 W max 1011.93 W
Temp: avg 54.6 C min 41 C max 58 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.625     1965     256.7       41          none   |================================|
      62.656     1965     282.9       41          none   |================================|
     113.503     1965     282.9       41          none   |================================|
     164.483     1530     372.5       50    SwPowerCap   |=========================       |
     215.323     1530     372.5       50    SwPowerCap   |=========================       |
     266.285     1372     447.0       52    SwPowerCap   |======================          |
     317.121     1372     447.0       52    SwPowerCap   |======================          |
     368.252     1372     523.0       53    SwPowerCap   |======================          |
     419.020     1372     523.0       53    SwPowerCap   |======================          |
     470.172     1410     596.8       54    SwPowerCap   |=======================         |
     520.964     1410     596.8       54    SwPowerCap   |=======================         |
     571.174     1440     672.6       55    SwPowerCap   |=======================         |
     621.959     1440     672.6       55    SwPowerCap   |=======================         |
     672.323     1350     742.5       55    SwPowerCap   |======================          |
     723.103     1350     742.5       55    SwPowerCap   |======================          |
     773.577     1372     814.4       55    SwPowerCap   |======================          |
     824.512     1372     814.4       55    SwPowerCap   |======================          |
     874.801     1402     873.1       56    SwPowerCap   |=======================         |
     925.849     1402     873.1       56    SwPowerCap   |=======================         |
     976.102     1417     960.7       56    SwPowerCap   |=======================         |
    1027.140     1417     960.7       56    SwPowerCap   |=======================         |
    1077.616     1395    1011.9       56    SwPowerCap   |=======================         |
    1128.533     1410    1011.9       56    SwPowerCap   |=======================         |
    1179.055     1410     991.6       57    SwPowerCap   |=======================         |
    1229.914     1425     991.1       57    SwPowerCap   |=======================         |
    1280.379     1425     991.1       57    SwPowerCap   |=======================         |
    1331.250     1410     987.3       57    SwPowerCap   |=======================         |
    1381.429     1410     987.3       57    SwPowerCap   |=======================         |
    1432.273     1380     986.9       57    SwPowerCap   |======================          |
    1483.394     1380     986.9       57    SwPowerCap   |======================          |
    1534.201     1380     983.4       57    SwPowerCap   |======================          |
    1584.311     1380     983.4       57    SwPowerCap   |======================          |
    1635.103     1410     984.7       57    SwPowerCap   |=======================         |
    1686.250     1410     984.7       57    SwPowerCap   |=======================         |
    1737.015     1432     985.1       57    SwPowerCap   |=======================         |
    1787.300     1432     985.1       57    SwPowerCap   |=======================         |
    1838.075     1432     984.6       57    SwPowerCap   |=======================         |
    1888.397     1432     984.6       57    SwPowerCap   |=======================         |
    1939.140     1432     983.9       57    SwPowerCap   |=======================         |
    1989.403     1432     983.9       57    SwPowerCap   |=======================         |
    2040.452     1432     983.9       58    SwPowerCap   |=======================         |
    2090.814     1432     983.9       58    SwPowerCap   |=======================         |
Average Runtime: 105.898 us
Average Throughput: 1297.85 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2109.832 ms (41 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2041 J (avg 967.4 W over window)
SM Clock: avg 1483.7 MHz sd 109.7 MHz min 1417 MHz max 1965 MHz
Power: avg 805.8 W min 257.675 W max 1012.86 W
Temp: avg 52.4 C min 37 C max 55 C
Throttle: SwPowerCap

Trace (41 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.652     1965     257.7       37          none   |================================|
      87.343     1965     257.7       37          none   |================================|
     137.654     1462     352.6       47          none   |========================        |
     188.537     1462     352.6       47          none   |========================        |
     238.820     1477     430.9       49    SwPowerCap   |========================        |
     289.728     1477     430.9       49    SwPowerCap   |========================        |
     340.115     1477     507.7       50    SwPowerCap   |========================        |
     391.022     1477     507.7       50    SwPowerCap   |========================        |
     441.292     1447     584.1       52    SwPowerCap   |========================        |
     492.152     1447     584.1       52    SwPowerCap   |========================        |
     542.253     1417     646.6       51    SwPowerCap   |=======================         |
     592.978     1417     646.6       51    SwPowerCap   |=======================         |
     644.104     1440     727.3       52    SwPowerCap   |=======================         |
     694.815     1440     727.3       52    SwPowerCap   |=======================         |
     745.063     1455     799.4       53    SwPowerCap   |========================        |
     796.009     1455     799.4       53    SwPowerCap   |========================        |
     846.257     1462     873.5       53    SwPowerCap   |========================        |
     897.048     1462     873.5       53    SwPowerCap   |========================        |
     947.385     1462     946.8       54    SwPowerCap   |========================        |
     998.215     1462     946.8       54    SwPowerCap   |========================        |
    1048.482     1462    1012.9       54    SwPowerCap   |========================        |
    1099.385     1462    1012.9       54    SwPowerCap   |========================        |
    1149.525     1462     993.8       54    SwPowerCap   |========================        |
    1200.410     1462     993.8       54    SwPowerCap   |========================        |
    1250.644     1462     989.8       55    SwPowerCap   |========================        |
    1301.589     1462     989.8       55    SwPowerCap   |========================        |
    1351.695     1462     986.5       55    SwPowerCap   |========================        |
    1402.548     1462     986.5       55    SwPowerCap   |========================        |
    1452.672     1462     982.2       55    SwPowerCap   |========================        |
    1503.525     1462     982.2       55    SwPowerCap   |========================        |
    1553.757     1462     984.5       55    SwPowerCap   |========================        |
    1604.580     1462     984.5       55    SwPowerCap   |========================        |
    1654.665     1462     986.4       55    SwPowerCap   |========================        |
    1705.407     1462     986.4       55    SwPowerCap   |========================        |
    1755.692     1462     987.1       55    SwPowerCap   |========================        |
    1806.422     1462     987.1       55    SwPowerCap   |========================        |
    1856.552     1462     987.1       55    SwPowerCap   |========================        |
    1907.305     1462     987.1       55    SwPowerCap   |========================        |
    1957.529     1462     987.4       55    SwPowerCap   |========================        |
    2008.177     1462     987.4       55    SwPowerCap   |========================        |
    2058.400     1462     988.0       55    SwPowerCap   |========================        |
Average Runtime: 106.297 us
Average Throughput: 1292.97 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2130.948 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2116 J (avg 993.1 W over window)
SM Clock: avg 1464.7 MHz sd 113.4 MHz min 1417 MHz max 1965 MHz
Power: avg 797.4 W min 233.232 W max 1001.38 W
Temp: avg 44.7 C min 31 C max 47 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.294     1965     233.2       31          none   |================================|
      55.204     1965     233.2       31          none   |================================|
     105.640     1432     324.0       40          none   |=======================         |
     156.484     1432     324.0       40          none   |=======================         |
     206.645     1455     401.1       42    SwPowerCap   |========================        |
     257.559     1455     401.1       42    SwPowerCap   |========================        |
     308.045     1500     480.7       43    SwPowerCap   |========================        |
     359.005     1500     480.7       43    SwPowerCap   |========================        |
     409.307     1485     558.2       44    SwPowerCap   |========================        |
     460.171     1485     558.2       44    SwPowerCap   |========================        |
     510.534     1425     633.6       44    SwPowerCap   |=======================         |
     561.299     1425     633.6       44    SwPowerCap   |=======================         |
     611.577     1447     703.4       45    SwPowerCap   |========================        |
     662.352     1447     703.4       45    SwPowerCap   |========================        |
     712.637     1432     778.2       45    SwPowerCap   |=======================         |
     763.466     1432     778.2       45    SwPowerCap   |=======================         |
     813.696     1417     852.4       45    SwPowerCap   |=======================         |
     864.482     1417     852.4       45    SwPowerCap   |=======================         |
     914.813     1432     925.9       46    SwPowerCap   |=======================         |
     965.792     1432     925.9       46    SwPowerCap   |=======================         |
    1015.900     1440    1001.4       46    SwPowerCap   |=======================         |
    1066.752     1440    1001.4       46    SwPowerCap   |=======================         |
    1117.175     1440     991.7       46    SwPowerCap   |=======================         |
    1168.129     1440     991.7       46    SwPowerCap   |=======================         |
    1218.565     1432     990.5       46    SwPowerCap   |=======================         |
    1269.449     1432     990.5       46    SwPowerCap   |=======================         |
    1319.829     1432     986.1       47    SwPowerCap   |=======================         |
    1370.618     1432     986.1       47    SwPowerCap   |=======================         |
    1420.806     1432     981.7       47    SwPowerCap   |=======================         |
    1471.577     1432     981.7       47    SwPowerCap   |=======================         |
    1521.877     1432     981.0       47    SwPowerCap   |=======================         |
    1572.723     1432     981.0       47    SwPowerCap   |=======================         |
    1623.854     1432     984.3       47    SwPowerCap   |=======================         |
    1674.631     1432     984.3       47    SwPowerCap   |=======================         |
    1724.742     1432     984.4       47    SwPowerCap   |=======================         |
    1775.514     1432     984.4       47    SwPowerCap   |=======================         |
    1825.779     1432     984.6       47    SwPowerCap   |=======================         |
    1876.618     1432     984.6       47    SwPowerCap   |=======================         |
    1926.955     1432     985.3       47    SwPowerCap   |=======================         |
    1977.828     1432     985.3       47    SwPowerCap   |=======================         |
    2028.648     1432     984.5       47    SwPowerCap   |=======================         |
    2079.529     1432     984.5       47    SwPowerCap   |=======================         |
Average Runtime: 105.408 us
Average Throughput: 1303.88 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2165.149 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2136 J (avg 986.6 W over window)
SM Clock: avg 1447.8 MHz sd 148.8 MHz min 1297 MHz max 1965 MHz
Power: avg 793.2 W min 222.266 W max 997.622 W
Temp: avg 43.9 C min 30 C max 47 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.265     1965     222.3       30          none   |================================|
      77.009     1965     262.4       38          none   |================================|
     128.093     1965     262.4       38          none   |================================|
     178.919     1297     353.2       39    SwPowerCap   |=====================           |
     230.010     1297     353.2       39    SwPowerCap   |=====================           |
     280.802     1470     430.9       41    SwPowerCap   |========================        |
     331.756     1470     430.9       41    SwPowerCap   |========================        |
     382.646     1432     515.1       42    SwPowerCap   |=======================         |
     433.660     1432     515.1       42    SwPowerCap   |=======================         |
     484.560     1455     593.4       43    SwPowerCap   |========================        |
     535.560     1455     593.4       43    SwPowerCap   |========================        |
     586.516     1365     666.5       43    SwPowerCap   |======================          |
     637.426     1365     666.5       43    SwPowerCap   |======================          |
     688.444     1432     736.7       44    SwPowerCap   |=======================         |
     739.362     1432     736.7       44    SwPowerCap   |=======================         |
     790.415     1365     808.0       44    SwPowerCap   |======================          |
     841.352     1365     808.0       44    SwPowerCap   |======================          |
     892.410     1432     881.6       45    SwPowerCap   |=======================         |
     943.380     1432     881.6       45    SwPowerCap   |=======================         |
     994.336     1432     955.9       45    SwPowerCap   |=======================         |
    1044.818     1432     955.9       45    SwPowerCap   |=======================         |
    1095.832     1432     997.6       45    SwPowerCap   |=======================         |
    1145.969     1432     987.0       45    SwPowerCap   |=======================         |
    1196.923     1432     987.0       45    SwPowerCap   |=======================         |
    1248.047     1365     988.6       46    SwPowerCap   |======================          |
    1298.945     1365     988.6       46    SwPowerCap   |======================          |
    1349.938     1425     983.3       46    SwPowerCap   |=======================         |
    1400.882     1425     983.3       46    SwPowerCap   |=======================         |
    1451.821     1365     981.9       46    SwPowerCap   |======================          |
    1502.782     1365     981.9       46    SwPowerCap   |======================          |
    1553.659     1425     979.5       46    SwPowerCap   |=======================         |
    1604.671     1425     979.5       46    SwPowerCap   |=======================         |
    1655.591     1432     983.0       46    SwPowerCap   |=======================         |
    1706.615     1432     983.0       46    SwPowerCap   |=======================         |
    1757.535     1432     985.6       46    SwPowerCap   |=======================         |
    1808.544     1432     985.6       46    SwPowerCap   |=======================         |
    1859.502     1402     985.8       46    SwPowerCap   |=======================         |
    1910.547     1402     985.8       46    SwPowerCap   |=======================         |
    1961.625     1417     984.9       46    SwPowerCap   |=======================         |
    2011.750     1417     984.9       46    SwPowerCap   |=======================         |
    2062.817     1365     984.3       47    SwPowerCap   |======================          |
    2113.831     1365     984.3       47    SwPowerCap   |======================          |
Average Runtime: 108.703 us
Average Throughput: 1264.35 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2155.678 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2139 J (avg 992.5 W over window)
SM Clock: avg 1466.2 MHz sd 113.6 MHz min 1380 MHz max 1965 MHz
Power: avg 809.4 W min 249.108 W max 1011.44 W
Temp: avg 47.7 C min 38 C max 50 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.304     1965     249.1       38          none   |================================|
      81.469     1965     249.1       38          none   |================================|
     132.286     1447     339.4       43          none   |========================        |
     182.356     1447     339.4       43          none   |========================        |
     233.205     1470     422.0       45    SwPowerCap   |========================        |
     283.314     1470     422.0       45    SwPowerCap   |========================        |
     334.225     1485     501.6       46    SwPowerCap   |========================        |
     384.309     1485     501.6       46    SwPowerCap   |========================        |
     435.196     1477     579.3       47    SwPowerCap   |========================        |
     485.309     1477     579.3       47    SwPowerCap   |========================        |
     536.256     1380     654.5       47    SwPowerCap   |======================          |
     586.512     1380     654.5       47    SwPowerCap   |======================          |
     637.459     1410     724.0       47    SwPowerCap   |=======================         |
     687.766     1410     724.0       47    SwPowerCap   |=======================         |
     738.595     1440     798.6       48    SwPowerCap   |=======================         |
     788.779     1440     798.6       48    SwPowerCap   |=======================         |
     839.583     1447     872.3       48    SwPowerCap   |========================        |
     890.643     1447     872.3       48    SwPowerCap   |========================        |
     941.343     1447     945.8       49    SwPowerCap   |========================        |
     992.434     1447     945.8       49    SwPowerCap   |========================        |
    1042.734     1447    1011.4       49    SwPowerCap   |========================        |
    1093.757     1447    1011.4       49    SwPowerCap   |========================        |
    1144.462     1447     997.5       49    SwPowerCap   |========================        |
    1195.583     1447     997.5       49    SwPowerCap   |========================        |
    1246.269     1455     995.5       49    SwPowerCap   |========================        |
    1296.511     1455     995.5       49    SwPowerCap   |========================        |
    1347.252     1432     990.6       49    SwPowerCap   |=======================         |
    1397.452     1432     990.6       49    SwPowerCap   |=======================         |
    1448.280     1432     986.3       49    SwPowerCap   |=======================         |
    1498.540     1432     986.3       49    SwPowerCap   |=======================         |
    1549.468     1425     984.2       49    SwPowerCap   |=======================         |
    1599.831     1425     984.2       49    SwPowerCap   |=======================         |
    1650.632     1440     988.7       50    SwPowerCap   |=======================         |
    1700.845     1440     988.7       50    SwPowerCap   |=======================         |
    1751.634     1447     988.2       50    SwPowerCap   |========================        |
    1801.700     1447     988.2       50    SwPowerCap   |========================        |
    1852.525     1440     989.3       50    SwPowerCap   |=======================         |
    1902.645     1440     989.3       50    SwPowerCap   |=======================         |
    1953.532     1425     989.9       50    SwPowerCap   |=======================         |
    2003.628     1425     989.9       50    SwPowerCap   |=======================         |
    2054.455     1432     988.4       50    SwPowerCap   |=======================         |
    2104.645     1432     988.4       50    SwPowerCap   |=======================         |
Average Runtime: 107.833 us
Average Throughput: 1274.56 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2147.931 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2057 J (avg 957.9 W over window)
SM Clock: avg 1503.0 MHz sd 106.9 MHz min 1432 MHz max 1965 MHz
Power: avg 790.4 W min 219.699 W max 992.505 W
Temp: avg 41.2 C min 27 C max 44 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.347     1965     219.7       27          none   |================================|
      60.626     1965     219.7       27          none   |================================|
     111.743     1567     290.5       36          none   |==========================      |
     162.818     1567     290.5       36          none   |==========================      |
     213.844     1432     354.3       37    SwPowerCap   |=======================         |
     264.771     1432     354.3       37    SwPowerCap   |=======================         |
     315.718     1530     434.8       39    SwPowerCap   |=========================       |
     366.614     1530     434.8       39    SwPowerCap   |=========================       |
     417.586     1515     518.6       40    SwPowerCap   |=========================       |
     468.584     1515     518.6       40    SwPowerCap   |=========================       |
     519.566     1462     595.1       41    SwPowerCap   |========================        |
     570.559     1462     682.7       41    SwPowerCap   |========================        |
     621.630     1462     682.7       41    SwPowerCap   |========================        |
     672.698     1462     740.3       41    SwPowerCap   |========================        |
     723.699     1462     740.3       41    SwPowerCap   |========================        |
     774.833     1485     828.2       42    SwPowerCap   |========================        |
     825.011     1485     828.2       42    SwPowerCap   |========================        |
     875.126     1485     903.4       42    SwPowerCap   |========================        |
     926.103     1485     903.4       42    SwPowerCap   |========================        |
     977.167     1485     979.3       43    SwPowerCap   |========================        |
    1027.626     1485     979.3       43    SwPowerCap   |========================        |
    1078.627     1477     992.5       43    SwPowerCap   |========================        |
    1129.677     1477     992.5       43    SwPowerCap   |========================        |
    1180.640     1462     988.6       43    SwPowerCap   |========================        |
    1231.771     1462     988.6       43    SwPowerCap   |========================        |
    1282.825     1462     986.5       43    SwPowerCap   |========================        |
    1332.896     1462     986.5       43    SwPowerCap   |========================        |
    1383.984     1462     981.2       43    SwPowerCap   |========================        |
    1435.079     1462     981.2       43    SwPowerCap   |========================        |
    1486.058     1477     980.7       43    SwPowerCap   |========================        |
    1537.077     1477     980.7       43    SwPowerCap   |========================        |
    1588.051     1477     982.8       44    SwPowerCap   |========================        |
    1638.929     1477     982.8       44    SwPowerCap   |========================        |
    1689.758     1477     984.9       43    SwPowerCap   |========================        |
    1740.711     1477     984.9       43    SwPowerCap   |========================        |
    1791.520     1462     986.0       44    SwPowerCap   |========================        |
    1842.459     1462     986.0       44    SwPowerCap   |========================        |
    1893.267     1477     986.5       44    SwPowerCap   |========================        |
    1944.404     1477     986.5       44    SwPowerCap   |========================        |
    1995.278     1477     985.3       44    SwPowerCap   |========================        |
    2045.920     1477     985.3       44    SwPowerCap   |========================        |
    2096.655     1470     986.3       44    SwPowerCap   |========================        |
Average Runtime: 105.247 us
Average Throughput: 1305.87 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2150.457 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2080 J (avg 967.5 W over window)
SM Clock: avg 1477.7 MHz sd 111.1 MHz min 1395 MHz max 1965 MHz
Power: avg 795.9 W min 248.935 W max 992.551 W
Temp: avg 41.9 C min 28 C max 45 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.229     1965     248.9       28          none   |================================|
      61.280     1965     248.9       28          none   |================================|
     112.199     1485     327.6       37    SwPowerCap   |========================        |
     163.246     1485     327.6       37    SwPowerCap   |========================        |
     214.264     1492     399.2       38    SwPowerCap   |========================        |
     265.335     1492     399.2       38    SwPowerCap   |========================        |
     316.416     1477     460.6       40    SwPowerCap   |========================        |
     367.423     1477     460.6       40    SwPowerCap   |========================        |
     418.542     1500     556.4       41    SwPowerCap   |========================        |
     469.569     1500     556.4       41    SwPowerCap   |========================        |
     519.712     1395     629.3       42    SwPowerCap   |=======================         |
     570.565     1395     629.3       42    SwPowerCap   |=======================         |
     621.574     1447     701.6       42    SwPowerCap   |========================        |
     672.612     1447     701.6       42    SwPowerCap   |========================        |
     723.616     1447     772.1       42    SwPowerCap   |========================        |
     774.684     1447     772.1       42    SwPowerCap   |========================        |
     825.650     1447     844.4       43    SwPowerCap   |========================        |
     876.710     1447     844.4       43    SwPowerCap   |========================        |
     927.586     1447     916.9       43    SwPowerCap   |========================        |
     978.666     1447     916.9       43    SwPowerCap   |========================        |
    1029.698     1447     990.9       43    SwPowerCap   |========================        |
    1080.693     1447     990.9       43    SwPowerCap   |========================        |
    1131.604     1447     992.6       44    SwPowerCap   |========================        |
    1182.654     1447     992.6       44    SwPowerCap   |========================        |
    1233.653     1455     989.2       44    SwPowerCap   |========================        |
    1284.628     1455     989.2       44    SwPowerCap   |========================        |
    1335.675     1447     987.5       44    SwPowerCap   |========================        |
    1386.550     1447     987.5       44    SwPowerCap   |========================        |
    1437.525     1432     984.0       44    SwPowerCap   |=======================         |
    1488.411     1432     984.0       44    SwPowerCap   |=======================         |
    1539.373     1447     979.2       44    SwPowerCap   |========================        |
    1590.163     1447     979.2       44    SwPowerCap   |========================        |
    1641.146     1462     984.2       44    SwPowerCap   |========================        |
    1692.055     1462     984.2       44    SwPowerCap   |========================        |
    1743.110     1447     985.6       44    SwPowerCap   |========================        |
    1794.107     1455     985.6       44    SwPowerCap   |========================        |
    1845.076     1455     986.3       44    SwPowerCap   |========================        |
    1896.063     1455     987.9       44    SwPowerCap   |========================        |
    1946.917     1455     987.9       44    SwPowerCap   |========================        |
    1997.873     1432     988.3       45    SwPowerCap   |=======================         |
    2048.215     1432     988.3       45    SwPowerCap   |=======================         |
    2099.173     1455     989.1       45    SwPowerCap   |========================        |
Average Runtime: 107.174 us
Average Throughput: 1282.39 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2138.660 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2085 J (avg 975.0 W over window)
SM Clock: avg 1469.3 MHz sd 114.6 MHz min 1342 MHz max 1965 MHz
Power: avg 796.2 W min 246.843 W max 1001.18 W
Temp: avg 51.9 C min 37 C max 55 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.649     1965     246.8       37          none   |================================|
      61.791     1965     246.8       37          none   |================================|
     112.840     1530     295.3       47          none   |=========================       |
     163.770     1530     295.3       47          none   |=========================       |
     213.963     1410     375.2       48    SwPowerCap   |=======================         |
     264.874     1410     375.2       48    SwPowerCap   |=======================         |
     315.060     1462     456.0       50    SwPowerCap   |========================        |
     365.983     1462     456.0       50    SwPowerCap   |========================        |
     416.213     1470     546.8       51    SwPowerCap   |========================        |
     467.113     1470     546.8       51    SwPowerCap   |========================        |
     517.253     1455     624.6       52    SwPowerCap   |========================        |
     568.175     1455     624.6       52    SwPowerCap   |========================        |
     618.304     1342     687.8       52    SwPowerCap   |======================          |
     669.170     1402     687.8       52    SwPowerCap   |=======================         |
     719.318     1402     754.3       52    SwPowerCap   |=======================         |
     770.116     1417     826.8       52    SwPowerCap   |=======================         |
     821.239     1417     826.8       52    SwPowerCap   |=======================         |
     872.079     1440     900.6       53    SwPowerCap   |=======================         |
     922.229     1440     900.6       53    SwPowerCap   |=======================         |
     973.052     1455     989.7       53    SwPowerCap   |========================        |
    1024.186     1455     989.7       53    SwPowerCap   |========================        |
    1074.954     1455    1001.2       53    SwPowerCap   |========================        |
    1125.206     1455    1001.2       53    SwPowerCap   |========================        |
    1175.949     1440     995.8       54    SwPowerCap   |=======================         |
    1226.294     1440     995.8       54    SwPowerCap   |=======================         |
    1277.211     1455     992.4       54    SwPowerCap   |========================        |
    1327.738     1455     992.4       54    SwPowerCap   |========================        |
    1378.631     1447     988.2       54    SwPowerCap   |========================        |
    1428.959     1447     988.2       54    SwPowerCap   |========================        |
    1479.871     1447     984.1       54    SwPowerCap   |========================        |
    1530.011     1447     984.1       54    SwPowerCap   |========================        |
    1580.907     1440     983.1       54    SwPowerCap   |=======================         |
    1631.235     1440     983.1       54    SwPowerCap   |=======================         |
    1682.134     1440     987.2       54    SwPowerCap   |=======================         |
    1732.529     1440     987.2       54    SwPowerCap   |=======================         |
    1783.430     1455     988.7       55    SwPowerCap   |========================        |
    1833.813     1455     988.7       55    SwPowerCap   |========================        |
    1884.674     1440     989.3       55    SwPowerCap   |=======================         |
    1934.958     1440     989.3       55    SwPowerCap   |=======================         |
    1985.695     1440     989.2       55    SwPowerCap   |=======================         |
    2036.504     1440     989.2       55    SwPowerCap   |=======================         |
    2087.257     1440     988.3       55    SwPowerCap   |=======================         |
Average Runtime: 106.155 us
Average Throughput: 1294.71 TFLOP/s
```

```
Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 2152.128 ms (42 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 2135 J (avg 992.4 W over window)
SM Clock: avg 1495.8 MHz sd 131.1 MHz min 1440 MHz max 1965 MHz
Power: avg 808.2 W min 216.999 W max 1017.14 W
Temp: avg 50.0 C min 34 C max 54 C
Throttle: SwPowerCap

Trace (42 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.216     1965     217.0       34          none   |================================|
      75.169     1965     281.7       34          none   |================================|
     126.230     1965     281.7       34          none   |================================|
     176.947     1462     369.7       44    SwPowerCap   |========================        |
     227.270     1462     369.7       44    SwPowerCap   |========================        |
     277.999     1477     446.0       45    SwPowerCap   |========================        |
     328.200     1477     446.0       45    SwPowerCap   |========================        |
     378.909     1507     523.2       47    SwPowerCap   |=========================       |
     429.047     1507     523.2       47    SwPowerCap   |=========================       |
     479.872     1500     617.3       49    SwPowerCap   |========================        |
     530.248     1500     617.3       49    SwPowerCap   |========================        |
     581.107     1440     691.4       50    SwPowerCap   |=======================         |
     631.370     1440     691.4       50    SwPowerCap   |=======================         |
     682.251     1455     764.0       50    SwPowerCap   |========================        |
     732.456     1455     764.0       50    SwPowerCap   |========================        |
     783.341     1447     838.0       51    SwPowerCap   |========================        |
     833.601     1447     838.0       51    SwPowerCap   |========================        |
     884.449     1447     909.8       51    SwPowerCap   |========================        |
     934.849     1447     909.8       51    SwPowerCap   |========================        |
     985.698     1462     984.8       52    SwPowerCap   |========================        |
    1036.172     1462     984.8       52    SwPowerCap   |========================        |
    1087.079     1462    1017.1       52    SwPowerCap   |========================        |
    1137.370     1462    1017.1       52    SwPowerCap   |========================        |
    1188.113     1455     998.5       53    SwPowerCap   |========================        |
    1238.306     1455     998.5       53    SwPowerCap   |========================        |
    1289.049     1455     997.4       53    SwPowerCap   |========================        |
    1340.174     1455     997.4       53    SwPowerCap   |========================        |
    1390.995     1447     991.9       53    SwPowerCap   |========================        |
    1442.026     1447     991.9       53    SwPowerCap   |========================        |
    1492.815     1462     989.5       53    SwPowerCap   |========================        |
    1543.886     1462     989.5       53    SwPowerCap   |========================        |
    1594.644     1455     987.4       53    SwPowerCap   |========================        |
    1645.747     1455     987.4       53    SwPowerCap   |========================        |
    1696.459     1455     989.4       53    SwPowerCap   |========================        |
    1746.565     1455     989.4       53    SwPowerCap   |========================        |
    1797.269     1447     990.2       54    SwPowerCap   |========================        |
    1847.610     1447     990.2       54    SwPowerCap   |========================        |
    1898.462     1455     991.7       54    SwPowerCap   |========================        |
    1948.838     1455     991.7       54    SwPowerCap   |========================        |
    1999.746     1447     991.0       54    SwPowerCap   |========================        |
    2050.039     1447     991.0       54    SwPowerCap   |========================        |
    2100.852     1455     989.0       54    SwPowerCap   |========================        |
Average Runtime: 106.152 us
Average Throughput: 1294.74 TFLOP/s
```

</details>

### 8192x8192x8192

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4035.337 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3969 J (avg 983.6 W over window)
SM Clock: avg 1300.0 MHz sd 134.7 MHz min 1245 MHz max 1965 MHz
Power: avg 887.2 W min 225.516 W max 1012.52 W
Temp: avg 46.7 C min 30 C max 49 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.771     1965     225.5       30          none   |================================|
      67.606     1965     249.2       39          none   |================================|
     118.493     1965     249.2       39          none   |================================|
     169.658     1312     342.0       40    SwPowerCap   |=====================           |
     220.545     1312     342.0       40    SwPowerCap   |=====================           |
     271.597     1305     423.3       42    SwPowerCap   |=====================           |
     322.483     1305     423.3       42    SwPowerCap   |=====================           |
     373.575     1305     502.0       44    SwPowerCap   |=====================           |
     424.462     1305     502.0       44    SwPowerCap   |=====================           |
     475.482     1305     580.5       44    SwPowerCap   |=====================           |
     526.320     1305     580.5       44    SwPowerCap   |=====================           |
     577.484     1245     650.7       45    SwPowerCap   |====================            |
     628.322     1245     650.7       45    SwPowerCap   |====================            |
     679.455     1260     727.4       46    SwPowerCap   |=====================           |
     730.374     1260     727.4       46    SwPowerCap   |=====================           |
     780.668     1245     818.4       46    SwPowerCap   |====================            |
     831.615     1245     818.4       46    SwPowerCap   |====================            |
     881.980     1312     880.5       47    SwPowerCap   |=====================           |
     932.894     1312     880.5       47    SwPowerCap   |=====================           |
     983.033     1275     971.9       47    SwPowerCap   |=====================           |
    1034.114     1275     971.9       47    SwPowerCap   |=====================           |
    1085.311     1245    1012.5       47    SwPowerCap   |====================            |
    1136.331     1245    1012.5       47    SwPowerCap   |====================            |
    1186.693     1320     998.0       47    SwPowerCap   |=====================           |
    1237.779     1320     998.0       47    SwPowerCap   |=====================           |
    1288.298     1275     995.3       48    SwPowerCap   |=====================           |
    1339.379     1275     995.3       48    SwPowerCap   |=====================           |
    1389.823     1297     991.2       48    SwPowerCap   |=====================           |
    1440.769     1312     991.2       48    SwPowerCap   |=====================           |
    1491.065     1312     987.0       48    SwPowerCap   |=====================           |
    1542.023     1252     987.0       48    SwPowerCap   |====================            |
    1593.177     1252     992.0       47    SwPowerCap   |====================            |
    1644.176     1320     993.1       48    SwPowerCap   |=====================           |
    1694.492     1320     993.1       48    SwPowerCap   |=====================           |
    1745.557     1275     990.1       48    SwPowerCap   |=====================           |
    1795.941     1275     990.1       48    SwPowerCap   |=====================           |
    1846.950     1275     991.3       48    SwPowerCap   |=====================           |
    1897.340     1275     991.3       48    SwPowerCap   |=====================           |
    1948.169     1305     987.8       48    SwPowerCap   |=====================           |
    1999.375     1305     987.8       48    SwPowerCap   |=====================           |
    2049.811     1290     990.6       48    SwPowerCap   |=====================           |
    2101.008     1290     990.6       48    SwPowerCap   |=====================           |
    2151.960     1245     994.1       48    SwPowerCap   |====================            |
    2203.147     1245     994.1       48    SwPowerCap   |====================            |
    2254.069     1245     992.6       48    SwPowerCap   |====================            |
    2305.221     1245     992.6       48    SwPowerCap   |====================            |
    2356.187     1260     994.3       48    SwPowerCap   |=====================           |
    2407.378     1260     994.3       48    SwPowerCap   |=====================           |
    2458.295     1252     993.0       48    SwPowerCap   |====================            |
    2508.504     1252     993.0       48    SwPowerCap   |====================            |
    2559.386     1252     991.0       48    SwPowerCap   |====================            |
    2609.545     1252     991.0       48    SwPowerCap   |====================            |
    2660.526     1305     991.0       48    SwPowerCap   |=====================           |
    2711.606     1305     991.0       48    SwPowerCap   |=====================           |
    2762.610     1245     993.1       48    SwPowerCap   |====================            |
    2813.793     1245     993.1       48    SwPowerCap   |====================            |
    2864.751     1245     992.3       48    SwPowerCap   |====================            |
    2915.926     1245     992.3       48    SwPowerCap   |====================            |
    2966.940     1245     992.2       48    SwPowerCap   |====================            |
    3017.965     1245     992.2       48    SwPowerCap   |====================            |
    3069.058     1267     991.4       48    SwPowerCap   |=====================           |
    3119.970     1267     991.4       48    SwPowerCap   |=====================           |
    3171.143     1245     991.1       48    SwPowerCap   |====================            |
    3222.126     1245     991.1       48    SwPowerCap   |====================            |
    3273.347     1245     991.3       48    SwPowerCap   |====================            |
    3324.332     1245     991.3       48    SwPowerCap   |====================            |
    3374.513     1245     991.2       48    SwPowerCap   |====================            |
    3425.579     1245     991.2       48    SwPowerCap   |====================            |
    3476.770     1252     991.1       48    SwPowerCap   |====================            |
    3527.746     1252     991.1       48    SwPowerCap   |====================            |
    3578.922     1305     993.7       49    SwPowerCap   |=====================           |
    3629.890     1305     993.7       49    SwPowerCap   |=====================           |
    3680.274     1275     992.7       48    SwPowerCap   |=====================           |
    3731.300     1275     992.7       48    SwPowerCap   |=====================           |
    3781.614     1282     991.6       48    SwPowerCap   |=====================           |
    3832.619     1282     991.6       48    SwPowerCap   |=====================           |
    3882.918     1267     991.3       48    SwPowerCap   |=====================           |
    3933.886     1267     991.3       48    SwPowerCap   |=====================           |
    3984.186     1290     989.9       48    SwPowerCap   |=====================           |
Average Runtime: 802.202 us
Average Throughput: 1370.62 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4068.116 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4048 J (avg 995.1 W over window)
SM Clock: avg 1179.0 MHz sd 135.8 MHz min 1110 MHz max 1965 MHz
Power: avg 887.1 W min 204.283 W max 1006.39 W
Temp: avg 47.9 C min 32 C max 50 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.296     1965     204.3       32          none   |================================|
      59.834     1965     204.3       32          none   |================================|
     110.826     1425     273.0       40          none   |=======================         |
     161.758     1425     273.0       40          none   |=======================         |
     212.698     1170     361.7       42    SwPowerCap   |===================             |
     263.732     1170     361.7       42    SwPowerCap   |===================             |
     314.774     1230     427.5       44    SwPowerCap   |====================            |
     365.843     1230     427.5       44    SwPowerCap   |====================            |
     416.625     1207     531.8       45    SwPowerCap   |====================            |
     467.724     1207     531.8       45    SwPowerCap   |====================            |
     518.626     1185     617.7       46    SwPowerCap   |===================             |
     568.749     1185     617.7       46    SwPowerCap   |===================             |
     619.438     1110     693.2       46    SwPowerCap   |==================              |
     670.423     1110     693.2       46    SwPowerCap   |==================              |
     721.180     1110     772.8       46    SwPowerCap   |==================              |
     771.279     1132     772.8       46    SwPowerCap   |==================              |
     822.157     1132     845.2       47    SwPowerCap   |==================              |
     873.241     1125     917.5       47    SwPowerCap   |==================              |
     932.764     1125     917.5       47    SwPowerCap   |==================              |
     983.166     1140     992.8       48    SwPowerCap   |===================             |
    1033.560     1140     992.8       48    SwPowerCap   |===================             |
    1083.992     1147    1006.4       48    SwPowerCap   |===================             |
    1134.910     1147    1006.4       48    SwPowerCap   |===================             |
    1185.167     1132     998.6       48    SwPowerCap   |==================              |
    1236.078     1132     998.6       48    SwPowerCap   |==================              |
    1286.178     1177     998.6       49    SwPowerCap   |===================             |
    1336.940     1177     998.6       49    SwPowerCap   |===================             |
    1387.091     1132     989.9       49    SwPowerCap   |==================              |
    1437.887     1132     989.9       49    SwPowerCap   |==================              |
    1488.271     1170     983.4       49    SwPowerCap   |===================             |
    1539.096     1170     983.4       49    SwPowerCap   |===================             |
    1589.330     1162     986.0       48    SwPowerCap   |===================             |
    1640.241     1162     986.0       48    SwPowerCap   |===================             |
    1690.631     1200     987.8       49    SwPowerCap   |====================            |
    1741.533     1200     987.8       49    SwPowerCap   |====================            |
    1791.838     1147     992.5       49    SwPowerCap   |===================             |
    1842.767     1147     992.5       49    SwPowerCap   |===================             |
    1892.869     1132     995.5       49    SwPowerCap   |==================              |
    1943.761     1132     995.5       49    SwPowerCap   |==================              |
    1994.064     1147     994.6       49    SwPowerCap   |===================             |
    2044.203     1147     994.6       49    SwPowerCap   |===================             |
    2094.468     1147     993.7       49    SwPowerCap   |===================             |
    2145.279     1147     993.7       49    SwPowerCap   |===================             |
    2195.512     1140     993.5       49    SwPowerCap   |===================             |
    2246.288     1140     993.5       49    SwPowerCap   |===================             |
    2297.464     1140     993.3       49    SwPowerCap   |===================             |
    2348.252     1140     993.3       49    SwPowerCap   |===================             |
    2398.505     1110     994.3       49    SwPowerCap   |==================              |
    2449.293     1110     994.3       49    SwPowerCap   |==================              |
    2499.434     1147     994.5       49    SwPowerCap   |===================             |
    2550.227     1147     994.5       49    SwPowerCap   |===================             |
    2600.319     1185     993.5       50    SwPowerCap   |===================             |
    2651.156     1185     993.5       50    SwPowerCap   |===================             |
    2702.228     1117     995.3       50    SwPowerCap   |==================              |
    2753.082     1117     995.3       50    SwPowerCap   |==================              |
    2803.162     1140     993.6       50    SwPowerCap   |===================             |
    2854.084     1140     993.6       50    SwPowerCap   |===================             |
    2904.342     1110     992.0       50    SwPowerCap   |==================              |
    2955.232     1110     992.0       50    SwPowerCap   |==================              |
    3006.213     1170     988.7       50    SwPowerCap   |===================             |
    3057.072     1170     988.7       50    SwPowerCap   |===================             |
    3107.514     1140     989.6       50    SwPowerCap   |===================             |
    3158.426     1140     989.6       50    SwPowerCap   |===================             |
    3208.702     1147     989.4       50    SwPowerCap   |===================             |
    3259.510     1147     989.4       50    SwPowerCap   |===================             |
    3309.611     1170     989.3       50    SwPowerCap   |===================             |
    3360.493     1170     989.3       50    SwPowerCap   |===================             |
    3410.547     1185     987.8       50    SwPowerCap   |===================             |
    3461.292     1185     987.8       50    SwPowerCap   |===================             |
    3511.382     1200     991.0       50    SwPowerCap   |====================            |
    3562.164     1200     991.0       50    SwPowerCap   |====================            |
    3612.247     1125     991.4       50    SwPowerCap   |==================              |
    3663.008     1125     991.4       50    SwPowerCap   |==================              |
    3713.295     1140     989.2       50    SwPowerCap   |===================             |
    3764.154     1140     989.2       50    SwPowerCap   |===================             |
    3814.515     1125     989.4       50    SwPowerCap   |==================              |
    3865.352     1125     989.4       50    SwPowerCap   |==================              |
    3915.650     1155     988.6       50    SwPowerCap   |===================             |
    3966.498     1155     988.6       50    SwPowerCap   |===================             |
    4016.916     1155     991.9       50    SwPowerCap   |===================             |
Average Runtime: 819.721 us
Average Throughput: 1341.32 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4121.778 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4063 J (avg 985.8 W over window)
SM Clock: avg 1256.2 MHz sd 143.8 MHz min 1162 MHz max 1965 MHz
Power: avg 891.8 W min 264.379 W max 1019.84 W
Temp: avg 56.3 C min 42 C max 59 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.290     1965     264.4       42          none   |================================|
      63.565     1965     264.4       42          none   |================================|
     114.460     1965     264.4       42          none   |================================|
     164.850     1305     360.0       50    SwPowerCap   |=====================           |
     215.758     1305     360.0       50    SwPowerCap   |=====================           |
     265.997     1207     437.6       52    SwPowerCap   |====================            |
     316.767     1207     437.6       52    SwPowerCap   |====================            |
     366.987     1170     509.6       53    SwPowerCap   |===================             |
     417.792     1170     509.6       53    SwPowerCap   |===================             |
     467.912     1290     589.1       54    SwPowerCap   |=====================           |
     518.687     1290     589.1       54    SwPowerCap   |=====================           |
     568.843     1237     664.6       55    SwPowerCap   |====================            |
     619.725     1170     664.6       55    SwPowerCap   |===================             |
     669.864     1170     732.6       55    SwPowerCap   |===================             |
     720.874     1162     804.0       55    SwPowerCap   |===================             |
     771.323     1162     804.0       55    SwPowerCap   |===================             |
     822.205     1245     873.5       56    SwPowerCap   |====================            |
     872.426     1245     873.5       56    SwPowerCap   |====================            |
     923.314     1237     946.3       56    SwPowerCap   |====================            |
     973.558     1237     946.3       56    SwPowerCap   |====================            |
    1024.432     1267    1019.8       56    SwPowerCap   |=====================           |
    1074.635     1267    1019.8       56    SwPowerCap   |=====================           |
    1125.536     1162    1004.9       56    SwPowerCap   |===================             |
    1175.681     1162    1004.9       56    SwPowerCap   |===================             |
    1226.515     1260     997.0       56    SwPowerCap   |=====================           |
    1276.733     1260     997.0       56    SwPowerCap   |=====================           |
    1327.521     1237     996.3       57    SwPowerCap   |====================            |
    1377.758     1237     996.3       57    SwPowerCap   |====================            |
    1428.503     1200     990.1       57    SwPowerCap   |====================            |
    1478.816     1200     990.1       57    SwPowerCap   |====================            |
    1529.560     1275     985.7       57    SwPowerCap   |=====================           |
    1579.694     1275     985.7       57    SwPowerCap   |=====================           |
    1630.519     1162     989.9       58    SwPowerCap   |===================             |
    1680.766     1162     989.9       58    SwPowerCap   |===================             |
    1731.799     1200     991.9       57    SwPowerCap   |====================            |
    1782.038     1200     991.9       57    SwPowerCap   |====================            |
    1832.990     1162     992.5       57    SwPowerCap   |===================             |
    1884.089     1162     992.5       57    SwPowerCap   |===================             |
    1935.036     1252     991.4       57    SwPowerCap   |====================            |
    1986.110     1252     991.4       57    SwPowerCap   |====================            |
    2037.224     1162     989.3       57    SwPowerCap   |===================             |
    2088.340     1162     989.3       57    SwPowerCap   |===================             |
    2139.356     1222     990.9       57    SwPowerCap   |====================            |
    2190.481     1222     990.9       57    SwPowerCap   |====================            |
    2241.623     1252     992.8       57    SwPowerCap   |====================            |
    2292.791     1252     992.8       57    SwPowerCap   |====================            |
    2343.962     1215     988.8       57    SwPowerCap   |====================            |
    2395.133     1215     988.8       57    SwPowerCap   |====================            |
    2446.249     1230     990.8       57    SwPowerCap   |====================            |
    2497.328     1230     990.8       57    SwPowerCap   |====================            |
    2547.573     1230     987.5       58    SwPowerCap   |====================            |
    2598.694     1230     987.5       58    SwPowerCap   |====================            |
    2649.851     1230     982.3       58    SwPowerCap   |====================            |
    2700.829     1230     982.3       58    SwPowerCap   |====================            |
    2751.101     1237     982.6       58    SwPowerCap   |====================            |
    2801.959     1237     982.6       58    SwPowerCap   |====================            |
    2853.098     1230     982.5       58    SwPowerCap   |====================            |
    2904.021     1230     982.5       58    SwPowerCap   |====================            |
    2955.196     1267     984.1       58    SwPowerCap   |=====================           |
    3006.096     1267     984.1       58    SwPowerCap   |=====================           |
    3057.167     1245     983.7       58    SwPowerCap   |====================            |
    3108.146     1245     983.7       58    SwPowerCap   |====================            |
    3158.516     1215     984.1       58    SwPowerCap   |====================            |
    3209.426     1215     984.1       58    SwPowerCap   |====================            |
    3259.830     1267     982.5       58    SwPowerCap   |=====================           |
    3310.729     1267     982.5       58    SwPowerCap   |=====================           |
    3361.013     1215     984.8       58    SwPowerCap   |====================            |
    3411.775     1215     984.8       58    SwPowerCap   |====================            |
    3462.045     1260     984.2       58    SwPowerCap   |=====================           |
    3512.809     1260     984.2       58    SwPowerCap   |=====================           |
    3562.951     1267     983.7       59    SwPowerCap   |=====================           |
    3613.686     1267     983.7       59    SwPowerCap   |=====================           |
    3664.832     1245     984.1       59    SwPowerCap   |====================            |
    3715.593     1245     984.1       59    SwPowerCap   |====================            |
    3765.860     1237     984.6       59    SwPowerCap   |====================            |
    3816.769     1237     984.6       59    SwPowerCap   |====================            |
    3867.130     1267     986.9       59    SwPowerCap   |=====================           |
    3918.022     1267     986.9       59    SwPowerCap   |=====================           |
    3968.565     1237     986.3       59    SwPowerCap   |====================            |
    4019.526     1237     986.3       59    SwPowerCap   |====================            |
    4070.601     1237     988.7       59    SwPowerCap   |====================            |
Average Runtime: 820.367 us
Average Throughput: 1340.27 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4133.657 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4121 J (avg 997.1 W over window)
SM Clock: avg 1207.6 MHz sd 169.2 MHz min 1057 MHz max 1965 MHz
Power: avg 897.6 W min 235.047 W max 1007.55 W
Temp: avg 53.5 C min 37 C max 57 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.606     1965     235.0       37          none   |================================|
      70.437     1965     235.0       37          none   |================================|
     120.613     1837     335.7       47          none   |==============================  |
     171.380     1837     335.7       47          none   |==============================  |
     222.451     1200     416.4       48    SwPowerCap   |====================            |
     273.235     1200     416.4       48    SwPowerCap   |====================            |
     324.377     1170     493.4       49    SwPowerCap   |===================             |
     375.154     1170     493.4       49    SwPowerCap   |===================             |
     425.255     1170     570.4       50    SwPowerCap   |===================             |
     476.033     1170     570.4       50    SwPowerCap   |===================             |
     526.157     1155     633.4       51    SwPowerCap   |===================             |
     576.902     1155     633.4       51    SwPowerCap   |===================             |
     627.249     1117     717.9       51    SwPowerCap   |==================              |
     678.123     1117     717.9       51    SwPowerCap   |==================              |
     728.325     1155     792.6       52    SwPowerCap   |===================             |
     779.178     1155     792.6       52    SwPowerCap   |===================             |
     829.432     1057     865.9       52    SwPowerCap   |=================               |
     880.269     1057     865.9       52    SwPowerCap   |=================               |
     930.401     1132     945.0       52    SwPowerCap   |==================              |
     981.328     1132     945.0       52    SwPowerCap   |==================              |
    1032.222     1117    1000.3       53    SwPowerCap   |==================              |
    1083.214     1117    1000.3       53    SwPowerCap   |==================              |
    1133.563     1260    1007.6       53    SwPowerCap   |=====================           |
    1184.485     1260    1007.6       53    SwPowerCap   |=====================           |
    1234.797     1132     997.7       53    SwPowerCap   |==================              |
    1285.651     1132     997.7       53    SwPowerCap   |==================              |
    1335.891     1087     994.9       53    SwPowerCap   |==================              |
    1386.694     1087     994.9       53    SwPowerCap   |==================              |
    1436.817     1102     992.1       53    SwPowerCap   |==================              |
    1487.578     1102     992.1       53    SwPowerCap   |==================              |
    1538.671     1117     990.0       54    SwPowerCap   |==================              |
    1589.429     1117     990.0       54    SwPowerCap   |==================              |
    1640.415     1117     993.6       54    SwPowerCap   |==================              |
    1691.171     1117     993.6       54    SwPowerCap   |==================              |
    1742.166     1162     992.9       54    SwPowerCap   |===================             |
    1792.980     1110     992.9       54    SwPowerCap   |==================              |
    1843.939     1110     995.6       54    SwPowerCap   |==================              |
    1894.708     1125     991.6       54    SwPowerCap   |==================              |
    1945.779     1125     991.6       55    SwPowerCap   |==================              |
    1996.536     1177     999.6       55    SwPowerCap   |===================             |
    2047.041     1177     999.6       55    SwPowerCap   |===================             |
    2097.955     1087     997.0       55    SwPowerCap   |==================              |
    2149.018     1087     997.0       55    SwPowerCap   |==================              |
    2199.847     1110     996.4       55    SwPowerCap   |==================              |
    2250.895     1110     996.4       55    SwPowerCap   |==================              |
    2301.677     1147     997.8       55    SwPowerCap   |===================             |
    2352.782     1147     997.8       55    SwPowerCap   |===================             |
    2403.498     1170     997.8       55    SwPowerCap   |===================             |
    2454.457     1170     997.8       55    SwPowerCap   |===================             |
    2505.215     1237     995.8       55    SwPowerCap   |====================            |
    2556.163     1237     995.8       55    SwPowerCap   |====================            |
    2606.925     1170    1000.5       56    SwPowerCap   |===================             |
    2657.866     1170    1000.5       56    SwPowerCap   |===================             |
    2708.640     1162    1001.7       55    SwPowerCap   |===================             |
    2759.662     1162    1001.7       55    SwPowerCap   |===================             |
    2810.466     1132     997.6       55    SwPowerCap   |==================              |
    2861.572     1132     997.6       55    SwPowerCap   |==================              |
    2912.348     1290     998.4       56    SwPowerCap   |=====================           |
    2963.477     1290     998.4       56    SwPowerCap   |=====================           |
    3013.857     1162     993.3       55    SwPowerCap   |===================             |
    3064.887     1162     993.3       55    SwPowerCap   |===================             |
    3115.807     1237     990.4       56    SwPowerCap   |====================            |
    3166.915     1237     990.4       56    SwPowerCap   |====================            |
    3217.675     1275     993.0       56    SwPowerCap   |=====================           |
    3268.795     1275     993.0       56    SwPowerCap   |=====================           |
    3319.574     1207     991.3       56    SwPowerCap   |====================            |
    3370.573     1207     991.3       56    SwPowerCap   |====================            |
    3421.311     1215     991.8       56    SwPowerCap   |====================            |
    3472.262     1215     991.8       56    SwPowerCap   |====================            |
    3523.045     1237     993.9       56    SwPowerCap   |====================            |
    3573.741     1237     993.9       56    SwPowerCap   |====================            |
    3624.619     1162     988.1       56    SwPowerCap   |===================             |
    3675.363     1162     988.1       56    SwPowerCap   |===================             |
    3726.338     1282     990.8       57    SwPowerCap   |=====================           |
    3777.136     1282     990.8       57    SwPowerCap   |=====================           |
    3828.136     1275     991.6       57    SwPowerCap   |=====================           |
    3878.890     1275     991.6       57    SwPowerCap   |=====================           |
    3929.888     1230     992.3       57    SwPowerCap   |====================            |
    3980.668     1230     992.3       57    SwPowerCap   |====================            |
    4031.709     1237     990.5       57    SwPowerCap   |====================            |
    4082.642     1237     990.5       57    SwPowerCap   |====================            |
Average Runtime: 805.383 us
Average Throughput: 1365.2 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4069.567 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4060 J (avg 997.9 W over window)
SM Clock: avg 1280.5 MHz sd 142.1 MHz min 1125 MHz max 1965 MHz
Power: avg 896.0 W min 237.531 W max 1017.47 W
Temp: avg 46.1 C min 31 C max 49 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.318     1965     237.5       31          none   |================================|
      56.961     1965     280.2       38          none   |================================|
     107.834     1965     280.2       38          none   |================================|
     158.103     1425     377.5       42    SwPowerCap   |=======================         |
     208.895     1425     377.5       42    SwPowerCap   |=======================         |
     260.040     1162     453.2       42    SwPowerCap   |===================             |
     310.815     1162     453.2       42    SwPowerCap   |===================             |
     361.937     1327     534.6       43    SwPowerCap   |======================          |
     412.703     1327     534.6       43    SwPowerCap   |======================          |
     463.788     1297     616.4       44    SwPowerCap   |=====================           |
     514.573     1297     616.4       44    SwPowerCap   |=====================           |
     565.709     1125     686.0       44    SwPowerCap   |==================              |
     616.490     1125     686.0       44    SwPowerCap   |==================              |
     666.774     1237     755.3       44    SwPowerCap   |====================            |
     717.551     1237     755.3       44    SwPowerCap   |====================            |
     767.908     1260     829.1       45    SwPowerCap   |=====================           |
     818.770     1260     829.1       45    SwPowerCap   |=====================           |
     869.168     1245     901.0       45    SwPowerCap   |====================            |
     920.110     1245     901.0       45    SwPowerCap   |====================            |
     970.583     1252     977.5       46    SwPowerCap   |====================            |
    1021.457     1252     977.5       46    SwPowerCap   |====================            |
    1071.604     1252    1017.5       46    SwPowerCap   |====================            |
    1122.527     1252    1017.5       46    SwPowerCap   |====================            |
    1172.849     1237     997.4       46    SwPowerCap   |====================            |
    1223.737     1237     997.4       46    SwPowerCap   |====================            |
    1274.113     1260     999.3       46    SwPowerCap   |=====================           |
    1324.966     1260     999.3       46    SwPowerCap   |=====================           |
    1375.354     1275     991.0       46    SwPowerCap   |=====================           |
    1426.134     1275     991.0       46    SwPowerCap   |=====================           |
    1476.257     1267     989.1       47    SwPowerCap   |=====================           |
    1527.058     1267     989.1       47    SwPowerCap   |=====================           |
    1578.136     1267     991.4       46    SwPowerCap   |=====================           |
    1628.918     1267     991.4       46    SwPowerCap   |=====================           |
    1680.035     1290     991.6       46    SwPowerCap   |=====================           |
    1730.822     1290     991.6       46    SwPowerCap   |=====================           |
    1781.907     1230     993.6       47    SwPowerCap   |====================            |
    1832.750     1230     993.6       47    SwPowerCap   |====================            |
    1882.975     1237     992.4       46    SwPowerCap   |====================            |
    1933.925     1237     992.4       46    SwPowerCap   |====================            |
    1984.265     1237     989.6       47    SwPowerCap   |====================            |
    2035.010     1237     989.6       47    SwPowerCap   |====================            |
    2085.387     1245     988.3       47    SwPowerCap   |====================            |
    2136.286     1245     988.3       47    SwPowerCap   |====================            |
    2186.648     1237     987.0       47    SwPowerCap   |====================            |
    2237.544     1237     987.0       47    SwPowerCap   |====================            |
    2287.671     1260     986.2       47    SwPowerCap   |=====================           |
    2338.552     1260     986.2       47    SwPowerCap   |=====================           |
    2388.772     1237     990.1       48    SwPowerCap   |====================            |
    2439.658     1237     990.1       48    SwPowerCap   |====================            |
    2490.060     1245     987.8       47    SwPowerCap   |====================            |
    2540.941     1245     987.8       47    SwPowerCap   |====================            |
    2591.055     1275     988.9       48    SwPowerCap   |=====================           |
    2641.900     1275     988.9       48    SwPowerCap   |=====================           |
    2692.078     1237     993.9       47    SwPowerCap   |====================            |
    2742.858     1237     993.9       47    SwPowerCap   |====================            |
    2793.954     1282     990.1       47    SwPowerCap   |=====================           |
    2844.732     1282     990.1       47    SwPowerCap   |=====================           |
    2895.757     1267     995.3       48    SwPowerCap   |=====================           |
    2946.635     1267     995.3       48    SwPowerCap   |=====================           |
    2997.631     1237     997.0       48    SwPowerCap   |====================            |
    3048.764     1237     997.0       48    SwPowerCap   |====================            |
    3099.766     1252     996.6       48    SwPowerCap   |====================            |
    3150.677     1252     996.6       48    SwPowerCap   |====================            |
    3201.753     1267     996.5       48    SwPowerCap   |=====================           |
    3252.796     1267     996.5       48    SwPowerCap   |=====================           |
    3303.901     1230     998.1       48    SwPowerCap   |====================            |
    3354.909     1237     994.7       48    SwPowerCap   |====================            |
    3406.000     1237     994.7       48    SwPowerCap   |====================            |
    3457.093     1215     996.6       48    SwPowerCap   |====================            |
    3508.054     1215     996.6       48    SwPowerCap   |====================            |
    3559.108     1200     994.3       48    SwPowerCap   |====================            |
    3610.060     1200     994.3       48    SwPowerCap   |====================            |
    3661.051     1260     992.1       48    SwPowerCap   |=====================           |
    3711.972     1260     992.1       48    SwPowerCap   |=====================           |
    3762.911     1305     995.4       49    SwPowerCap   |=====================           |
    3813.969     1305     995.4       49    SwPowerCap   |=====================           |
    3864.904     1282     993.0       48    SwPowerCap   |=====================           |
    3915.915     1282     993.0       48    SwPowerCap   |=====================           |
    3966.987     1237     992.6       48    SwPowerCap   |====================            |
    4018.097     1237     992.6       48    SwPowerCap   |====================            |
Average Runtime: 810.778 us
Average Throughput: 1356.12 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4080.921 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4073 J (avg 998.1 W over window)
SM Clock: avg 1169.4 MHz sd 160.3 MHz min 1102 MHz max 1965 MHz
Power: avg 892.6 W min 223.26 W max 1019.05 W
Temp: avg 50.6 C min 35 C max 53 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.614     1965     223.3       35          none   |================================|
      54.496     1965     248.3       42          none   |================================|
     105.639     1965     248.3       42          none   |================================|
     155.958     1237     344.0       45    SwPowerCap   |====================            |
     207.037     1237     344.0       45    SwPowerCap   |====================            |
     258.226     1222     428.3       46    SwPowerCap   |====================            |
     309.368     1222     428.3       46    SwPowerCap   |====================            |
     360.487     1192     513.0       48    SwPowerCap   |===================             |
     411.640     1192     513.0       48    SwPowerCap   |===================             |
     462.693     1207     593.6       48    SwPowerCap   |====================            |
     513.846     1207     593.6       48    SwPowerCap   |====================            |
     563.965     1177     671.8       49    SwPowerCap   |===================             |
     615.040     1177     671.8       49    SwPowerCap   |===================             |
     666.227     1117     741.8       49    SwPowerCap   |==================              |
     717.308     1117     741.8       49    SwPowerCap   |==================              |
     768.395     1117     814.1       49    SwPowerCap   |==================              |
     818.518     1117     814.1       49    SwPowerCap   |==================              |
     869.578     1125     887.5       50    SwPowerCap   |==================              |
     920.699     1125     887.5       50    SwPowerCap   |==================              |
     971.640     1110     963.2       50    SwPowerCap   |==================              |
    1022.682     1110     963.2       50    SwPowerCap   |==================              |
    1073.597     1140    1019.0       50    SwPowerCap   |===================             |
    1124.523     1140    1019.0       50    SwPowerCap   |===================             |
    1175.538     1125    1008.1       50    SwPowerCap   |==================              |
    1226.461     1125    1008.1       50    SwPowerCap   |==================              |
    1277.445     1110    1004.3       50    SwPowerCap   |==================              |
    1328.399     1110    1004.3       50    SwPowerCap   |==================              |
    1379.451     1132     998.3       51    SwPowerCap   |==================              |
    1430.499     1132     998.3       51    SwPowerCap   |==================              |
    1481.482     1102     992.1       51    SwPowerCap   |==================              |
    1532.536     1102     992.1       51    SwPowerCap   |==================              |
    1583.543     1125     987.8       51    SwPowerCap   |==================              |
    1634.570     1147     991.2       51    SwPowerCap   |===================             |
    1685.436     1147     991.2       51    SwPowerCap   |===================             |
    1736.538     1147     992.3       51    SwPowerCap   |===================             |
    1787.463     1147     992.3       51    SwPowerCap   |===================             |
    1838.496     1102     996.2       52    SwPowerCap   |==================              |
    1889.392     1102     996.2       52    SwPowerCap   |==================              |
    1940.431     1125     995.1       52    SwPowerCap   |==================              |
    1991.343     1125     995.1       52    SwPowerCap   |==================              |
    2041.458     1125     994.8       52    SwPowerCap   |==================              |
    2092.463     1125     994.8       52    SwPowerCap   |==================              |
    2143.536     1125     994.5       52    SwPowerCap   |==================              |
    2194.533     1125     994.5       52    SwPowerCap   |==================              |
    2245.513     1110     993.3       52    SwPowerCap   |==================              |
    2296.611     1110     993.3       52    SwPowerCap   |==================              |
    2347.662     1132     992.8       52    SwPowerCap   |==================              |
    2398.703     1132     992.8       52    SwPowerCap   |==================              |
    2449.689     1140     994.3       52    SwPowerCap   |===================             |
    2500.726     1140     994.3       52    SwPowerCap   |===================             |
    2551.826     1140     994.9       52    SwPowerCap   |===================             |
    2602.759     1140     994.9       52    SwPowerCap   |===================             |
    2653.794     1110     994.8       52    SwPowerCap   |==================              |
    2704.757     1110     994.8       52    SwPowerCap   |==================              |
    2755.698     1147     995.2       52    SwPowerCap   |===================             |
    2806.615     1147     995.2       52    SwPowerCap   |===================             |
    2857.600     1125     993.6       52    SwPowerCap   |==================              |
    2908.629     1125     993.6       52    SwPowerCap   |==================              |
    2959.553     1110     994.4       52    SwPowerCap   |==================              |
    3010.518     1110     994.4       52    SwPowerCap   |==================              |
    3061.502     1140     994.0       52    SwPowerCap   |===================             |
    3112.493     1140     994.0       52    SwPowerCap   |===================             |
    3162.620     1110     993.9       52    SwPowerCap   |==================              |
    3213.572     1110     993.9       52    SwPowerCap   |==================              |
    3264.617     1125     994.7       53    SwPowerCap   |==================              |
    3315.647     1125     994.7       53    SwPowerCap   |==================              |
    3366.695     1170     994.4       53    SwPowerCap   |===================             |
    3417.696     1170     994.4       53    SwPowerCap   |===================             |
    3468.737     1155     994.8       53    SwPowerCap   |===================             |
    3519.663     1155     994.8       53    SwPowerCap   |===================             |
    3570.629     1192     997.1       53    SwPowerCap   |===================             |
    3621.442     1192     997.1       53    SwPowerCap   |===================             |
    3672.269     1110     996.9       53    SwPowerCap   |==================              |
    3724.146     1110     996.9       53    SwPowerCap   |==================              |
    3775.034     1132     996.7       53    SwPowerCap   |==================              |
    3825.897     1132     996.7       53    SwPowerCap   |==================              |
    3876.832     1110     996.3       53    SwPowerCap   |==================              |
    3927.740     1110     996.3       53    SwPowerCap   |==================              |
    3978.745     1125     996.4       53    SwPowerCap   |==================              |
    4029.582     1125     996.4       53    SwPowerCap   |==================              |
Average Runtime: 821.292 us
Average Throughput: 1338.76 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 3997.153 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3922 J (avg 981.2 W over window)
SM Clock: avg 1298.2 MHz sd 137.7 MHz min 1170 MHz max 1965 MHz
Power: avg 887.3 W min 206.148 W max 1015.92 W
Temp: avg 46.0 C min 30 C max 49 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.353     1965     206.1       30          none   |================================|
      54.318     1965     248.6       33          none   |================================|
     105.076     1965     248.6       33          none   |================================|
     155.293     1365     342.5       40    SwPowerCap   |======================          |
     206.093     1365     342.5       40    SwPowerCap   |======================          |
     256.204     1297     427.9       41    SwPowerCap   |=====================           |
     307.077     1297     427.9       41    SwPowerCap   |=====================           |
     357.170     1297     507.7       43    SwPowerCap   |=====================           |
     408.030     1297     507.7       43    SwPowerCap   |=====================           |
     458.333     1282     577.7       44    SwPowerCap   |=====================           |
     509.295     1282     577.7       44    SwPowerCap   |=====================           |
     559.493     1170     671.7       44    SwPowerCap   |===================             |
     610.363     1170     671.7       44    SwPowerCap   |===================             |
     660.680     1230     732.2       44    SwPowerCap   |====================            |
     711.579     1230     732.2       44    SwPowerCap   |====================            |
     761.866     1275     806.5       45    SwPowerCap   |=====================           |
     812.774     1275     806.5       45    SwPowerCap   |=====================           |
     863.073     1290     895.3       45    SwPowerCap   |=====================           |
     913.926     1290     895.3       45    SwPowerCap   |=====================           |
     964.196     1237     969.2       46    SwPowerCap   |====================            |
    1014.612     1237     969.2       46    SwPowerCap   |====================            |
    1065.732     1327    1015.9       46    SwPowerCap   |======================          |
    1116.504     1327    1015.9       46    SwPowerCap   |======================          |
    1166.740     1252     996.8       46    SwPowerCap   |====================            |
    1217.505     1252     996.8       46    SwPowerCap   |====================            |
    1267.751     1320     993.8       46    SwPowerCap   |=====================           |
    1318.592     1320     993.8       46    SwPowerCap   |=====================           |
    1368.810     1237     988.7       46    SwPowerCap   |====================            |
    1419.718     1237     988.7       46    SwPowerCap   |====================            |
    1469.820     1252     984.4       47    SwPowerCap   |====================            |
    1520.760     1252     984.4       47    SwPowerCap   |====================            |
    1570.847     1297     985.1       47    SwPowerCap   |=====================           |
    1621.710     1297     985.1       47    SwPowerCap   |=====================           |
    1671.824     1290     990.2       47    SwPowerCap   |=====================           |
    1722.695     1290     990.2       47    SwPowerCap   |=====================           |
    1772.915     1237     990.3       47    SwPowerCap   |====================            |
    1823.836     1237     990.3       47    SwPowerCap   |====================            |
    1874.028     1312     987.8       47    SwPowerCap   |=====================           |
    1924.859     1312     987.8       47    SwPowerCap   |=====================           |
    1975.095     1297     987.8       47    SwPowerCap   |=====================           |
    2025.869     1297     987.8       47    SwPowerCap   |=====================           |
    2076.264     1297     989.2       47    SwPowerCap   |=====================           |
    2127.041     1297     989.2       47    SwPowerCap   |=====================           |
    2178.137     1282     989.0       47    SwPowerCap   |=====================           |
    2228.861     1282     989.0       47    SwPowerCap   |=====================           |
    2278.961     1237     989.6       47    SwPowerCap   |====================            |
    2329.690     1237     989.6       47    SwPowerCap   |====================            |
    2380.746     1260     989.2       48    SwPowerCap   |=====================           |
    2431.490     1260     989.2       48    SwPowerCap   |=====================           |
    2481.558     1260     989.1       48    SwPowerCap   |=====================           |
    2532.437     1260     989.1       48    SwPowerCap   |=====================           |
    2582.643     1305     989.2       48    SwPowerCap   |=====================           |
    2633.514     1305     989.2       48    SwPowerCap   |=====================           |
    2683.749     1237     990.8       48    SwPowerCap   |====================            |
    2734.627     1237     990.8       48    SwPowerCap   |====================            |
    2784.875     1230     991.8       48    SwPowerCap   |====================            |
    2835.757     1230     991.8       48    SwPowerCap   |====================            |
    2885.981     1282     993.3       48    SwPowerCap   |=====================           |
    2936.862     1282     993.3       48    SwPowerCap   |=====================           |
    2987.052     1252     994.4       48    SwPowerCap   |====================            |
    3037.980     1252     994.4       48    SwPowerCap   |====================            |
    3088.183     1260     992.0       48    SwPowerCap   |=====================           |
    3139.001     1260     992.0       48    SwPowerCap   |=====================           |
    3189.128     1192     992.6       48    SwPowerCap   |===================             |
    3239.880     1192     992.6       48    SwPowerCap   |===================             |
    3289.943     1237     990.6       48    SwPowerCap   |====================            |
    3340.718     1252     990.6       48    SwPowerCap   |====================            |
    3390.915     1252     994.0       48    SwPowerCap   |====================            |
    3441.668     1312     994.0       48    SwPowerCap   |=====================           |
    3491.855     1312     994.0       48    SwPowerCap   |=====================           |
    3542.677     1297     994.2       48    SwPowerCap   |=====================           |
    3592.864     1297     994.2       48    SwPowerCap   |=====================           |
    3643.747     1305     993.5       48    SwPowerCap   |=====================           |
    3693.953     1305     993.5       48    SwPowerCap   |=====================           |
    3744.812     1305     995.1       49    SwPowerCap   |=====================           |
    3794.986     1305     995.1       49    SwPowerCap   |=====================           |
    3845.793     1237     994.9       48    SwPowerCap   |====================            |
    3895.977     1237     994.9       48    SwPowerCap   |====================            |
    3946.856     1297     994.1       48    SwPowerCap   |=====================           |
Average Runtime: 798.217 us
Average Throughput: 1377.46 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4153.019 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4126 J (avg 993.5 W over window)
SM Clock: avg 1252.0 MHz sd 117.1 MHz min 1162 MHz max 1965 MHz
Power: avg 897.7 W min 254.388 W max 1013.96 W
Temp: avg 48.8 C min 34 C max 51 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.489     1965     254.4       34          none   |================================|
      85.402     1965     254.4       34          none   |================================|
     136.131     1320     337.8       42    SwPowerCap   |=====================           |
     187.224     1320     337.8       42    SwPowerCap   |=====================           |
     237.851     1275     418.5       44    SwPowerCap   |=====================           |
     288.884     1275     418.5       44    SwPowerCap   |=====================           |
     339.541     1275     497.9       46    SwPowerCap   |=====================           |
     390.571     1275     497.9       46    SwPowerCap   |=====================           |
     441.191     1260     574.4       46    SwPowerCap   |=====================           |
     492.281     1260     574.4       46    SwPowerCap   |=====================           |
     542.850     1230     649.1       47    SwPowerCap   |====================            |
     593.831     1230     649.1       47    SwPowerCap   |====================            |
     644.280     1230     720.9       47    SwPowerCap   |====================            |
     695.220     1260     720.9       47    SwPowerCap   |=====================           |
     745.661     1260     795.6       48    SwPowerCap   |=====================           |
     796.578     1230     866.4       48    SwPowerCap   |====================            |
     847.141     1230     866.4       48    SwPowerCap   |====================            |
     898.198     1222     926.9       48    SwPowerCap   |====================            |
     948.835     1222     926.9       48    SwPowerCap   |====================            |
     999.932     1237    1014.0       48    SwPowerCap   |====================            |
    1050.555     1237    1014.0       48    SwPowerCap   |====================            |
    1101.756     1215    1007.0       48    SwPowerCap   |====================            |
    1152.474     1215    1007.0       48    SwPowerCap   |====================            |
    1203.620     1245     994.2       49    SwPowerCap   |====================            |
    1254.425     1245     994.2       49    SwPowerCap   |====================            |
    1305.571     1252     991.1       49    SwPowerCap   |====================            |
    1356.413     1252     991.1       49    SwPowerCap   |====================            |
    1407.578     1222     985.7       49    SwPowerCap   |====================            |
    1458.235     1222     985.7       49    SwPowerCap   |====================            |
    1509.494     1245     982.9       49    SwPowerCap   |====================            |
    1560.218     1245     982.9       49    SwPowerCap   |====================            |
    1611.327     1230     985.1       49    SwPowerCap   |====================            |
    1662.034     1230     985.1       49    SwPowerCap   |====================            |
    1713.036     1215     982.9       49    SwPowerCap   |====================            |
    1763.699     1215     982.9       49    SwPowerCap   |====================            |
    1814.686     1215     985.2       50    SwPowerCap   |====================            |
    1865.360     1215     985.2       50    SwPowerCap   |====================            |
    1916.311     1260     985.2       50    SwPowerCap   |=====================           |
    1967.006     1260     985.2       50    SwPowerCap   |=====================           |
    2017.563     1252     985.4       50    SwPowerCap   |====================            |
    2068.310     1252     985.4       50    SwPowerCap   |====================            |
    2119.514     1230     986.9       50    SwPowerCap   |====================            |
    2170.005     1230     986.9       50    SwPowerCap   |====================            |
    2221.188     1230     987.1       50    SwPowerCap   |====================            |
    2271.707     1230     987.1       50    SwPowerCap   |====================            |
    2322.897     1162     990.8       51    SwPowerCap   |===================             |
    2374.536     1162     990.8       51    SwPowerCap   |===================             |
    2424.876     1237     991.8       50    SwPowerCap   |====================            |
    2475.251     1237     991.8       50    SwPowerCap   |====================            |
    2526.399     1207     993.1       50    SwPowerCap   |====================            |
    2577.472     1207     993.1       50    SwPowerCap   |====================            |
    2627.760     1162     992.7       50    SwPowerCap   |===================             |
    2678.770     1162     992.7       50    SwPowerCap   |===================             |
    2729.329     1237     992.4       50    SwPowerCap   |====================            |
    2780.288     1237     992.4       50    SwPowerCap   |====================            |
    2830.787     1237     992.6       50    SwPowerCap   |====================            |
    2881.686     1237     992.6       50    SwPowerCap   |====================            |
    2932.295     1237     993.8       50    SwPowerCap   |====================            |
    2983.238     1237     993.8       50    SwPowerCap   |====================            |
    3034.476     1245     993.1       50    SwPowerCap   |====================            |
    3085.719     1245     993.1       50    SwPowerCap   |====================            |
    3136.520     1260     991.9       50    SwPowerCap   |=====================           |
    3187.660     1260     991.9       50    SwPowerCap   |=====================           |
    3238.312     1162     991.2       51    SwPowerCap   |===================             |
    3289.351     1162     991.2       51    SwPowerCap   |===================             |
    3340.103     1267     989.8       51    SwPowerCap   |=====================           |
    3391.186     1267     989.8       51    SwPowerCap   |=====================           |
    3441.893     1230     989.5       51    SwPowerCap   |====================            |
    3492.137     1230     989.5       51    SwPowerCap   |====================            |
    3542.720     1237     988.7       51    SwPowerCap   |====================            |
    3593.611     1237     988.7       51    SwPowerCap   |====================            |
    3644.091     1237     989.6       51    SwPowerCap   |====================            |
    3695.103     1237     989.6       51    SwPowerCap   |====================            |
    3745.651     1230     989.6       51    SwPowerCap   |====================            |
    3796.495     1222     989.6       51    SwPowerCap   |====================            |
    3847.048     1222     989.9       51    SwPowerCap   |====================            |
    3898.084     1215     989.2       51    SwPowerCap   |====================            |
    3948.702     1215     989.2       51    SwPowerCap   |====================            |
    3999.762     1230     990.2       51    SwPowerCap   |====================            |
    4050.529     1230     990.2       51    SwPowerCap   |====================            |
    4101.564     1215     991.4       51    SwPowerCap   |====================            |
Average Runtime: 829.135 us
Average Throughput: 1326.09 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4030.959 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4014 J (avg 995.9 W over window)
SM Clock: avg 1301.6 MHz sd 165.2 MHz min 1140 MHz max 1965 MHz
Power: avg 884.8 W min 218.36 W max 1008.04 W
Temp: avg 54.5 C min 39 C max 57 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.674     1965     218.4       39          none   |================================|
      57.413     1965     235.5       39          none   |================================|
     108.452     1965     235.5       39          none   |================================|
     159.207     1837     330.9       48          none   |==============================  |
     209.435     1837     330.9       48          none   |==============================  |
     260.334     1207     411.8       50    SwPowerCap   |====================            |
     310.510     1207     411.8       50    SwPowerCap   |====================            |
     361.343     1320     496.4       51    SwPowerCap   |=====================           |
     411.609     1320     496.4       51    SwPowerCap   |=====================           |
     462.519     1312     577.9       53    SwPowerCap   |=====================           |
     512.637     1312     577.9       53    SwPowerCap   |=====================           |
     563.572     1155     643.0       52    SwPowerCap   |===================             |
     613.709     1155     643.0       52    SwPowerCap   |===================             |
     664.601     1170     724.4       53    SwPowerCap   |===================             |
     714.722     1170     724.4       53    SwPowerCap   |===================             |
     765.623     1207     798.5       54    SwPowerCap   |====================            |
     816.771     1207     798.5       54    SwPowerCap   |====================            |
     867.688     1140     872.5       54    SwPowerCap   |===================             |
     917.810     1140     872.5       54    SwPowerCap   |===================             |
     968.717     1297     944.1       54    SwPowerCap   |=====================           |
    1019.571     1297     944.1       54    SwPowerCap   |=====================           |
    1070.525     1282    1008.0       55    SwPowerCap   |=====================           |
    1121.656     1282    1008.0       55    SwPowerCap   |=====================           |
    1172.666     1297     998.8       55    SwPowerCap   |=====================           |
    1222.740     1297     998.8       55    SwPowerCap   |=====================           |
    1273.580     1297    1001.4       55    SwPowerCap   |=====================           |
    1324.606     1297    1001.4       55    SwPowerCap   |=====================           |
    1375.516     1252     996.9       55    SwPowerCap   |====================            |
    1426.631     1252     996.9       55    SwPowerCap   |====================            |
    1477.804     1252     992.1       55    SwPowerCap   |====================            |
    1528.906     1260     992.8       55    SwPowerCap   |=====================           |
    1581.128     1260     992.8       55    SwPowerCap   |=====================           |
    1632.139     1252     994.4       55    SwPowerCap   |====================            |
    1683.282     1252     994.4       55    SwPowerCap   |====================            |
    1734.368     1297     995.0       55    SwPowerCap   |=====================           |
    1785.441     1297     995.0       55    SwPowerCap   |=====================           |
    1836.523     1252     995.2       55    SwPowerCap   |====================            |
    1887.499     1252     995.2       55    SwPowerCap   |====================            |
    1938.653     1252     999.6       56    SwPowerCap   |====================            |
    1989.805     1252     999.6       56    SwPowerCap   |====================            |
    2040.490     1267     994.0       56    SwPowerCap   |=====================           |
    2091.565     1267     994.0       56    SwPowerCap   |=====================           |
    2142.646     1252     993.0       56    SwPowerCap   |====================            |
    2193.786     1252     993.0       56    SwPowerCap   |====================            |
    2244.752     1267     990.2       56    SwPowerCap   |=====================           |
    2295.788     1267     990.2       56    SwPowerCap   |=====================           |
    2346.698     1267     991.4       56    SwPowerCap   |=====================           |
    2397.727     1267     991.4       56    SwPowerCap   |=====================           |
    2448.803     1252     991.9       56    SwPowerCap   |====================            |
    2499.878     1252     991.9       56    SwPowerCap   |====================            |
    2550.850     1267     991.3       56    SwPowerCap   |=====================           |
    2601.814     1267     991.3       56    SwPowerCap   |=====================           |
    2652.866     1335     993.0       57    SwPowerCap   |======================          |
    2703.948     1335     993.0       57    SwPowerCap   |======================          |
    2755.072     1237     990.1       56    SwPowerCap   |====================            |
    2806.134     1237     990.1       56    SwPowerCap   |====================            |
    2857.172     1282     991.0       56    SwPowerCap   |=====================           |
    2908.267     1282     991.0       56    SwPowerCap   |=====================           |
    2959.270     1312     988.0       57    SwPowerCap   |=====================           |
    3009.921     1312     988.0       57    SwPowerCap   |=====================           |
    3060.962     1252     990.3       57    SwPowerCap   |====================            |
    3112.040     1252     990.3       57    SwPowerCap   |====================            |
    3163.026     1260     990.2       57    SwPowerCap   |=====================           |
    3214.136     1260     990.2       57    SwPowerCap   |=====================           |
    3265.212     1260     990.1       57    SwPowerCap   |=====================           |
    3316.160     1260     990.1       57    SwPowerCap   |=====================           |
    3367.253     1305     990.3       57    SwPowerCap   |=====================           |
    3418.234     1305     990.3       57    SwPowerCap   |=====================           |
    3469.286     1222     990.9       57    SwPowerCap   |====================            |
    3520.331     1222     990.9       57    SwPowerCap   |====================            |
    3571.414     1297     989.8       57    SwPowerCap   |=====================           |
    3622.570     1297     989.8       57    SwPowerCap   |=====================           |
    3673.674     1290     990.3       57    SwPowerCap   |=====================           |
    3724.766     1290     990.3       57    SwPowerCap   |=====================           |
    3775.740     1252     991.7       57    SwPowerCap   |====================            |
    3826.724     1252     991.7       57    SwPowerCap   |====================            |
    3877.734     1252     991.9       57    SwPowerCap   |====================            |
    3928.721     1252     993.7       57    SwPowerCap   |====================            |
    3979.792     1252     993.7       57    SwPowerCap   |====================            |
Average Runtime: 801.423 us
Average Throughput: 1371.95 TFLOP/s
```

```
Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Window: 4044.402 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3937 J (avg 973.6 W over window)
SM Clock: avg 1262.6 MHz sd 123.1 MHz min 1117 MHz max 1965 MHz
Power: avg 886.3 W min 225.913 W max 1013.58 W
Temp: avg 44.0 C min 29 C max 47 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.629     1965     225.9       29          none   |================================|
      56.886     1965     225.9       29          none   |================================|
     107.990     1312     315.6       37    SwPowerCap   |=====================           |
     158.266     1312     315.6       37    SwPowerCap   |=====================           |
     209.336     1290     402.6       38    SwPowerCap   |=====================           |
     259.578     1290     402.6       38    SwPowerCap   |=====================           |
     310.757     1290     486.0       40    SwPowerCap   |=====================           |
     360.905     1290     486.0       40    SwPowerCap   |=====================           |
     411.115     1305     566.4       41    SwPowerCap   |=====================           |
     462.119     1305     566.4       41    SwPowerCap   |=====================           |
     513.231     1162     642.5       42    SwPowerCap   |===================             |
     564.184     1162     642.5       42    SwPowerCap   |===================             |
     614.300     1335     698.7       42    SwPowerCap   |======================          |
     665.334     1335     698.7       42    SwPowerCap   |======================          |
     716.313     1117     775.8       43    SwPowerCap   |==================              |
     767.419     1117     775.8       43    SwPowerCap   |==================              |
     818.368     1275     849.8       43    SwPowerCap   |=====================           |
     869.472     1275     849.8       43    SwPowerCap   |=====================           |
     920.422     1275     922.7       43    SwPowerCap   |=====================           |
     971.513     1275     922.7       43    SwPowerCap   |=====================           |
    1022.667     1222    1013.6       44    SwPowerCap   |====================            |
    1073.699     1222    1013.6       44    SwPowerCap   |====================            |
    1124.727     1260    1001.6       43    SwPowerCap   |=====================           |
    1175.814     1260    1001.6       43    SwPowerCap   |=====================           |
    1226.899     1260     997.3       44    SwPowerCap   |=====================           |
    1277.903     1260     997.3       44    SwPowerCap   |=====================           |
    1328.811     1260     990.3       44    SwPowerCap   |=====================           |
    1379.773     1260     990.3       44    SwPowerCap   |=====================           |
    1430.601     1237     986.7       45    SwPowerCap   |====================            |
    1481.660     1237     986.7       45    SwPowerCap   |====================            |
    1532.415     1305     980.0       44    SwPowerCap   |=====================           |
    1583.566     1305     980.0       44    SwPowerCap   |=====================           |
    1634.322     1275     985.0       45    SwPowerCap   |=====================           |
    1684.490     1275     985.0       45    SwPowerCap   |=====================           |
    1735.267     1290     982.7       45    SwPowerCap   |=====================           |
    1785.390     1290     982.7       45    SwPowerCap   |=====================           |
    1836.127     1252     983.3       45    SwPowerCap   |====================            |
    1886.291     1252     983.3       45    SwPowerCap   |====================            |
    1937.164     1207     984.9       45    SwPowerCap   |====================            |
    1987.365     1207     984.9       45    SwPowerCap   |====================            |
    2038.400     1222     982.5       45    SwPowerCap   |====================            |
    2088.666     1222     982.5       45    SwPowerCap   |====================            |
    2139.588     1170     984.8       45    SwPowerCap   |===================             |
    2189.987     1170     984.8       45    SwPowerCap   |===================             |
    2240.921     1170     984.7       45    SwPowerCap   |===================             |
    2291.173     1170     984.7       45    SwPowerCap   |===================             |
    2342.093     1282     984.3       45    SwPowerCap   |=====================           |
    2392.528     1282     984.3       45    SwPowerCap   |=====================           |
    2443.460     1237     987.8       46    SwPowerCap   |====================            |
    2493.757     1237     987.8       46    SwPowerCap   |====================            |
    2544.611     1207     989.7       46    SwPowerCap   |====================            |
    2594.866     1207     989.7       46    SwPowerCap   |====================            |
    2645.657     1170     985.9       45    SwPowerCap   |===================             |
    2695.822     1170     985.9       45    SwPowerCap   |===================             |
    2746.594     1237     988.1       46    SwPowerCap   |====================            |
    2796.925     1237     988.1       46    SwPowerCap   |====================            |
    2847.761     1170     987.7       46    SwPowerCap   |===================             |
    2898.921     1237     988.4       46    SwPowerCap   |====================            |
    2949.724     1237     988.4       46    SwPowerCap   |====================            |
    2999.971     1297     987.4       46    SwPowerCap   |=====================           |
    3074.751     1297     987.4       46    SwPowerCap   |=====================           |
    3125.797     1170     987.0       46    SwPowerCap   |===================             |
    3176.847     1170     987.0       46    SwPowerCap   |===================             |
    3227.936     1305     985.9       46    SwPowerCap   |=====================           |
    3278.900     1305     985.9       46    SwPowerCap   |=====================           |
    3329.942     1260     984.2       46    SwPowerCap   |=====================           |
    3380.999     1260     984.2       46    SwPowerCap   |=====================           |
    3432.045     1237     982.4       47    SwPowerCap   |====================            |
    3483.054     1237     982.4       47    SwPowerCap   |====================            |
    3534.136     1207     983.8       46    SwPowerCap   |====================            |
    3585.221     1207     983.8       46    SwPowerCap   |====================            |
    3636.233     1237     985.2       46    SwPowerCap   |====================            |
    3687.206     1237     985.2       46    SwPowerCap   |====================            |
    3738.114     1237     982.4       47    SwPowerCap   |====================            |
    3789.104     1237     982.4       47    SwPowerCap   |====================            |
    3840.103     1237     984.1       47    SwPowerCap   |====================            |
    3891.073     1237     984.1       47    SwPowerCap   |====================            |
    3942.053     1275     983.0       46    SwPowerCap   |=====================           |
    3992.969     1275     983.0       46    SwPowerCap   |=====================           |
Average Runtime: 810.775 us
Average Throughput: 1356.13 TFLOP/s
```

</details>

### 16384x16384x16384

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5198.485 ms (100 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5175 J (avg 995.5 W over window)
SM Clock: avg 1233.4 MHz sd 109.0 MHz min 1177 MHz max 1965 MHz
Power: avg 917.1 W min 231.868 W max 1009.75 W
Temp: avg 52.5 C min 35 C max 55 C
Throttle: SwPowerCap

Trace (100 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       1.868     1965     231.9       35          none   |================================|
      60.657     1965     231.9       35          none   |================================|
     111.483     1305     324.6       44    SwPowerCap   |=====================           |
     163.583     1305     324.6       44    SwPowerCap   |=====================           |
     214.945     1297     407.6       46    SwPowerCap   |=====================           |
     266.993     1297     407.6       46    SwPowerCap   |=====================           |
     318.355     1305     487.9       48    SwPowerCap   |=====================           |
     370.199     1305     487.9       48    SwPowerCap   |=====================           |
     421.665     1305     564.5       49    SwPowerCap   |=====================           |
     473.127     1305     564.5       49    SwPowerCap   |=====================           |
     524.153     1305     640.5       50    SwPowerCap   |=====================           |
     576.028     1305     640.5       50    SwPowerCap   |=====================           |
     626.588     1215     711.6       50    SwPowerCap   |====================            |
     678.740     1215     711.6       50    SwPowerCap   |====================            |
     729.324     1222     786.0       51    SwPowerCap   |====================            |
     781.078     1222     786.0       51    SwPowerCap   |====================            |
     832.389     1207     860.4       52    SwPowerCap   |====================            |
     883.836     1207     860.4       52    SwPowerCap   |====================            |
     935.374     1215     920.7       52    SwPowerCap   |====================            |
     986.879     1215     920.7       52    SwPowerCap   |====================            |
    1038.491     1222    1009.8       52    SwPowerCap   |====================            |
    1089.742     1222    1009.8       52    SwPowerCap   |====================            |
    1140.693     1207    1003.7       52    SwPowerCap   |====================            |
    1192.586     1207    1003.7       52    SwPowerCap   |====================            |
    1244.032     1215    1001.1       53    SwPowerCap   |====================            |
    1296.015     1215    1001.1       53    SwPowerCap   |====================            |
    1347.088     1222     998.9       53    SwPowerCap   |====================            |
    1398.874     1222     998.9       53    SwPowerCap   |====================            |
    1451.118     1222     996.7       53    SwPowerCap   |====================            |
    1503.003     1222     996.7       53    SwPowerCap   |====================            |
    1554.928     1222     994.1       53    SwPowerCap   |====================            |
    1606.360     1222     996.6       53    SwPowerCap   |====================            |
    1658.255     1222     996.6       53    SwPowerCap   |====================            |
    1710.528     1222     996.9       53    SwPowerCap   |====================            |
    1762.504     1222     996.9       53    SwPowerCap   |====================            |
    1814.286     1192     996.9       53    SwPowerCap   |===================             |
    1865.671     1192     996.9       53    SwPowerCap   |===================             |
    1917.856     1200     997.1       53    SwPowerCap   |====================            |
    1970.044     1200     997.1       53    SwPowerCap   |====================            |
    2021.857     1230     996.8       53    SwPowerCap   |====================            |
    2074.429     1230     996.8       53    SwPowerCap   |====================            |
    2126.564     1192     996.8       53    SwPowerCap   |===================             |
    2179.332     1192     996.8       53    SwPowerCap   |===================             |
    2230.837     1200     996.8       53    SwPowerCap   |====================            |
    2282.617     1200     996.8       53    SwPowerCap   |====================            |
    2334.130     1192     996.6       54    SwPowerCap   |===================             |
    2386.899     1192     996.6       54    SwPowerCap   |===================             |
    2438.783     1200     996.6       54    SwPowerCap   |====================            |
    2491.281     1200     996.6       54    SwPowerCap   |====================            |
    2542.675     1207     996.8       54    SwPowerCap   |====================            |
    2595.000     1207     996.8       54    SwPowerCap   |====================            |
    2647.500     1222     996.9       54    SwPowerCap   |====================            |
    2699.107     1222     996.9       54    SwPowerCap   |====================            |
    2751.011     1207     996.9       54    SwPowerCap   |====================            |
    2803.027     1207     996.9       54    SwPowerCap   |====================            |
    2855.469     1207     997.2       54    SwPowerCap   |====================            |
    2907.566     1207     997.2       54    SwPowerCap   |====================            |
    2959.585     1222     997.4       54    SwPowerCap   |====================            |
    3010.648     1222     997.4       54    SwPowerCap   |====================            |
    3062.951     1222     997.4       54    SwPowerCap   |====================            |
    3115.531     1237     997.1       54    SwPowerCap   |====================            |
    3167.622     1237     997.1       54    SwPowerCap   |====================            |
    3219.084     1192     997.4       54    SwPowerCap   |===================             |
    3271.399     1192     997.4       54    SwPowerCap   |===================             |
    3322.811     1215     997.7       54    SwPowerCap   |====================            |
    3375.189     1215     997.7       54    SwPowerCap   |====================            |
    3428.045     1215     998.0       54    SwPowerCap   |====================            |
    3479.923     1215     998.0       54    SwPowerCap   |====================            |
    3531.777     1185     997.5       54    SwPowerCap   |===================             |
    3583.293     1185     997.5       54    SwPowerCap   |===================             |
    3635.115     1200     997.1       54    SwPowerCap   |====================            |
    3686.948     1200     997.1       54    SwPowerCap   |====================            |
    3739.170     1207     997.3       54    SwPowerCap   |====================            |
    3790.748     1207     997.3       54    SwPowerCap   |====================            |
    3842.468     1222     997.4       54    SwPowerCap   |====================            |
    3894.618     1222     997.4       54    SwPowerCap   |====================            |
    3946.678     1207     997.5       54    SwPowerCap   |====================            |
    3998.769     1207     997.5       54    SwPowerCap   |====================            |
    4049.967     1207     997.4       54    SwPowerCap   |====================            |
    4102.305     1207     997.4       54    SwPowerCap   |====================            |
    4154.527     1222     998.7       54    SwPowerCap   |====================            |
    4205.930     1222     998.7       54    SwPowerCap   |====================            |
    4258.305     1200     998.5       54    SwPowerCap   |====================            |
    4310.643     1200     998.1       54    SwPowerCap   |====================            |
    4362.648     1200     998.1       54    SwPowerCap   |====================            |
    4414.674     1207     998.0       54    SwPowerCap   |====================            |
    4466.754     1207     998.0       54    SwPowerCap   |====================            |
    4518.720     1200     997.9       54    SwPowerCap   |====================            |
    4570.412     1200     997.9       54    SwPowerCap   |====================            |
    4622.765     1177     998.1       54    SwPowerCap   |===================             |
    4674.649     1177     998.1       54    SwPowerCap   |===================             |
    4726.660     1185     997.8       55    SwPowerCap   |===================             |
    4778.572     1185     997.8       55    SwPowerCap   |===================             |
    4830.692     1200     997.8       54    SwPowerCap   |====================            |
    4883.282     1200     997.8       54    SwPowerCap   |====================            |
    4935.568     1200     997.9       55    SwPowerCap   |====================            |
    4987.319     1200     997.9       55    SwPowerCap   |====================            |
    5039.638     1222     998.3       55    SwPowerCap   |====================            |
    5091.516     1222     998.3       55    SwPowerCap   |====================            |
    5143.714     1207     997.9       55    SwPowerCap   |====================            |
Average Runtime: 6218.31 us
Average Throughput: 1414.55 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5133.412 ms (101 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5045 J (avg 982.8 W over window)
SM Clock: avg 1287.1 MHz sd 79.0 MHz min 1222 MHz max 1965 MHz
Power: avg 913.2 W min 221.525 W max 1013.76 W
Temp: avg 49.2 C min 32 C max 51 C
Throttle: SwPowerCap

Trace (101 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.759     1965     221.5       32          none   |================================|
      66.737     1357     273.1       39          none   |======================          |
     117.690     1357     273.1       39          none   |======================          |
     168.075     1350     360.3       42    SwPowerCap   |======================          |
     219.082     1350     360.3       42    SwPowerCap   |======================          |
     269.526     1380     442.5       44    SwPowerCap   |======================          |
     320.557     1380     442.5       44    SwPowerCap   |======================          |
     371.010     1365     528.1       45    SwPowerCap   |======================          |
     422.083     1365     528.1       45    SwPowerCap   |======================          |
     472.642     1387     610.0       47    SwPowerCap   |=======================         |
     523.625     1387     610.0       47    SwPowerCap   |=======================         |
     573.989     1222     684.4       47    SwPowerCap   |====================            |
     624.920     1222     684.4       47    SwPowerCap   |====================            |
     675.199     1230     756.6       47    SwPowerCap   |====================            |
     726.107     1230     756.6       47    SwPowerCap   |====================            |
     776.278     1275     829.8       48    SwPowerCap   |=====================           |
     827.180     1275     829.8       48    SwPowerCap   |=====================           |
     877.450     1275     903.4       48    SwPowerCap   |=====================           |
     928.354     1275     903.4       48    SwPowerCap   |=====================           |
     978.624     1282     977.0       49    SwPowerCap   |=====================           |
    1028.923     1282     977.0       49    SwPowerCap   |=====================           |
    1079.392     1305    1013.8       49    SwPowerCap   |=====================           |
    1130.335     1305    1013.8       49    SwPowerCap   |=====================           |
    1180.752     1305    1003.5       49    SwPowerCap   |=====================           |
    1231.726     1305    1003.5       49    SwPowerCap   |=====================           |
    1282.052     1290    1000.3       49    SwPowerCap   |=====================           |
    1333.054     1290    1000.3       49    SwPowerCap   |=====================           |
    1383.394     1237     994.2       50    SwPowerCap   |====================            |
    1434.342     1237     994.2       50    SwPowerCap   |====================            |
    1484.797     1297     987.2       50    SwPowerCap   |=====================           |
    1535.728     1297     987.2       50    SwPowerCap   |=====================           |
    1585.987     1275     986.5       50    SwPowerCap   |=====================           |
    1636.844     1275     986.5       50    SwPowerCap   |=====================           |
    1686.983     1290     989.3       50    SwPowerCap   |=====================           |
    1737.898     1290     989.3       50    SwPowerCap   |=====================           |
    1788.998     1237     991.1       50    SwPowerCap   |====================            |
    1839.837     1237     991.1       50    SwPowerCap   |====================            |
    1890.998     1297     991.3       50    SwPowerCap   |=====================           |
    1941.857     1297     991.3       50    SwPowerCap   |=====================           |
    1992.055     1305     993.3       50    SwPowerCap   |=====================           |
    2042.703     1305     993.3       50    SwPowerCap   |=====================           |
    2093.043     1275     992.2       50    SwPowerCap   |=====================           |
    2144.046     1275     992.2       50    SwPowerCap   |=====================           |
    2194.647     1290     990.8       50    SwPowerCap   |=====================           |
    2245.670     1290     990.8       50    SwPowerCap   |=====================           |
    2295.972     1275     991.6       50    SwPowerCap   |=====================           |
    2346.999     1275     991.6       50    SwPowerCap   |=====================           |
    2397.246     1290     990.7       50    SwPowerCap   |=====================           |
    2448.178     1290     990.7       50    SwPowerCap   |=====================           |
    2498.356     1305     991.6       50    SwPowerCap   |=====================           |
    2549.399     1305     991.6       50    SwPowerCap   |=====================           |
    2599.655     1237     992.0       50    SwPowerCap   |====================            |
    2650.587     1237     992.0       50    SwPowerCap   |====================            |
    2700.988     1237     991.7       50    SwPowerCap   |====================            |
    2751.868     1237     991.7       50    SwPowerCap   |====================            |
    2802.196     1237     990.5       50    SwPowerCap   |====================            |
    2853.044     1237     990.5       50    SwPowerCap   |====================            |
    2903.333     1297     989.3       50    SwPowerCap   |=====================           |
    2954.224     1297     989.3       50    SwPowerCap   |=====================           |
    3004.618     1297     988.5       50    SwPowerCap   |=====================           |
    3055.511     1297     988.5       50    SwPowerCap   |=====================           |
    3105.814     1237     989.4       50    SwPowerCap   |====================            |
    3156.842     1237     989.4       50    SwPowerCap   |====================            |
    3207.172     1237     989.4       50    SwPowerCap   |====================            |
    3258.229     1237     989.4       50    SwPowerCap   |====================            |
    3308.537     1305     988.4       50    SwPowerCap   |=====================           |
    3359.526     1305     988.4       50    SwPowerCap   |=====================           |
    3409.744     1237     988.5       50    SwPowerCap   |====================            |
    3460.734     1237     988.5       50    SwPowerCap   |====================            |
    3511.002     1305     988.1       51    SwPowerCap   |=====================           |
    3561.919     1305     988.1       51    SwPowerCap   |=====================           |
    3612.263     1237     987.9       51    SwPowerCap   |====================            |
    3663.206     1237     987.9       51    SwPowerCap   |====================            |
    3713.467     1305     988.9       51    SwPowerCap   |=====================           |
    3764.397     1237     988.9       51    SwPowerCap   |====================            |
    3814.714     1237     988.8       50    SwPowerCap   |====================            |
    3865.552     1237     989.0       50    SwPowerCap   |====================            |
    3915.835     1237     989.0       51    SwPowerCap   |====================            |
    3966.697     1305     988.9       51    SwPowerCap   |=====================           |
    4017.424     1305     988.9       51    SwPowerCap   |=====================           |
    4068.400     1297     988.5       50    SwPowerCap   |=====================           |
    4118.617     1297     988.5       50    SwPowerCap   |=====================           |
    4169.811     1237     988.8       51    SwPowerCap   |====================            |
    4220.140     1237     988.8       51    SwPowerCap   |====================            |
    4271.212     1290     989.2       51    SwPowerCap   |=====================           |
    4321.680     1290     989.2       51    SwPowerCap   |=====================           |
    4372.750     1297     990.1       51    SwPowerCap   |=====================           |
    4423.275     1297     990.1       51    SwPowerCap   |=====================           |
    4474.264     1297     989.8       51    SwPowerCap   |=====================           |
    4524.524     1297     989.8       51    SwPowerCap   |=====================           |
    4575.547     1237     988.9       51    SwPowerCap   |====================            |
    4625.841     1237     988.9       51    SwPowerCap   |====================            |
    4676.789     1305     989.3       51    SwPowerCap   |=====================           |
    4726.996     1305     989.3       51    SwPowerCap   |=====================           |
    4777.834     1237     989.4       51    SwPowerCap   |====================            |
    4828.117     1237     989.4       51    SwPowerCap   |====================            |
    4879.005     1237     990.5       51    SwPowerCap   |====================            |
    4929.283     1237     990.5       51    SwPowerCap   |====================            |
    4980.115     1237     989.9       51    SwPowerCap   |====================            |
    5031.068     1237     989.9       51    SwPowerCap   |====================            |
    5082.093     1305     989.8       51    SwPowerCap   |=====================           |
Average Runtime: 6149.07 us
Average Throughput: 1430.47 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5039.744 ms (99 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5007 J (avg 993.5 W over window)
SM Clock: avg 1369.4 MHz sd 108.4 MHz min 1275 MHz max 1965 MHz
Power: avg 908.5 W min 215.399 W max 1010.96 W
Temp: avg 45.0 C min 28 C max 48 C
Throttle: SwPowerCap

Trace (99 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.364     1965     215.4       28          none   |================================|
      64.161     1965     242.5       28          none   |================================|
     115.050     1965     242.5       28          none   |================================|
     166.229     1350     336.0       37    SwPowerCap   |======================          |
     217.131     1350     336.0       37    SwPowerCap   |======================          |
     267.439     1410     417.7       40    SwPowerCap   |=======================         |
     318.236     1410     417.7       40    SwPowerCap   |=======================         |
     368.709     1387     505.7       41    SwPowerCap   |=======================         |
     419.637     1387     505.7       41    SwPowerCap   |=======================         |
     470.028     1402     586.9       42    SwPowerCap   |=======================         |
     520.988     1402     586.9       42    SwPowerCap   |=======================         |
     571.325     1275     664.2       42    SwPowerCap   |=====================           |
     622.320     1275     664.2       42    SwPowerCap   |=====================           |
     672.769     1320     734.3       43    SwPowerCap   |=====================           |
     723.749     1320     734.3       43    SwPowerCap   |=====================           |
     774.470     1320     806.2       43    SwPowerCap   |=====================           |
     825.449     1320     806.2       43    SwPowerCap   |=====================           |
     876.094     1357     881.1       44    SwPowerCap   |======================          |
     927.057     1357     881.1       44    SwPowerCap   |======================          |
     977.571     1357     956.3       44    SwPowerCap   |======================          |
    1028.722     1357     956.3       44    SwPowerCap   |======================          |
    1079.896     1372    1011.0       44    SwPowerCap   |======================          |
    1130.823     1372    1011.0       44    SwPowerCap   |======================          |
    1181.126     1365    1002.1       45    SwPowerCap   |======================          |
    1231.980     1365    1002.1       45    SwPowerCap   |======================          |
    1282.421     1357     999.2       45    SwPowerCap   |======================          |
    1333.223     1357     999.2       45    SwPowerCap   |======================          |
    1383.691     1365     994.1       45    SwPowerCap   |======================          |
    1434.504     1365     994.1       45    SwPowerCap   |======================          |
    1484.962     1372     990.7       45    SwPowerCap   |======================          |
    1535.913     1372     990.7       45    SwPowerCap   |======================          |
    1586.265     1372     990.1       45    SwPowerCap   |======================          |
    1637.261     1372     990.1       45    SwPowerCap   |======================          |
    1687.658     1372     994.2       46    SwPowerCap   |======================          |
    1738.627     1372     994.2       46    SwPowerCap   |======================          |
    1789.327     1342     996.3       45    SwPowerCap   |======================          |
    1840.366     1372     996.3       45    SwPowerCap   |======================          |
    1891.092     1372     997.4       46    SwPowerCap   |======================          |
    1942.098     1342     997.3       46    SwPowerCap   |======================          |
    1992.652     1342     997.3       46    SwPowerCap   |======================          |
    2043.435     1327     995.0       45    SwPowerCap   |======================          |
    2093.646     1327     995.0       45    SwPowerCap   |======================          |
    2144.479     1372     993.5       46    SwPowerCap   |======================          |
    2195.641     1372     993.5       46    SwPowerCap   |======================          |
    2246.548     1357     993.5       46    SwPowerCap   |======================          |
    2297.708     1357     993.5       46    SwPowerCap   |======================          |
    2348.520     1380     996.0       47    SwPowerCap   |======================          |
    2398.938     1380     996.0       47    SwPowerCap   |======================          |
    2449.820     1342     995.4       46    SwPowerCap   |======================          |
    2500.342     1342     995.4       46    SwPowerCap   |======================          |
    2551.284     1305     995.3       46    SwPowerCap   |=====================           |
    2601.822     1305     995.3       46    SwPowerCap   |=====================           |
    2652.758     1357     994.9       46    SwPowerCap   |======================          |
    2703.163     1357     994.9       46    SwPowerCap   |======================          |
    2754.290     1305     995.4       46    SwPowerCap   |=====================           |
    2804.617     1305     995.4       46    SwPowerCap   |=====================           |
    2855.797     1342     995.7       47    SwPowerCap   |======================          |
    2906.236     1342     995.7       47    SwPowerCap   |======================          |
    2957.235     1365     994.1       47    SwPowerCap   |======================          |
    3007.827     1365     994.1       47    SwPowerCap   |======================          |
    3058.839     1357     994.6       46    SwPowerCap   |======================          |
    3109.056     1357     994.6       46    SwPowerCap   |======================          |
    3160.075     1335     994.8       46    SwPowerCap   |======================          |
    3210.447     1335     994.8       46    SwPowerCap   |======================          |
    3261.468     1342     992.5       47    SwPowerCap   |======================          |
    3311.670     1342     992.5       47    SwPowerCap   |======================          |
    3362.829     1327     990.5       47    SwPowerCap   |======================          |
    3413.956     1327     990.5       47    SwPowerCap   |======================          |
    3464.135     1342     990.7       47    SwPowerCap   |======================          |
    3514.591     1342     990.7       47    SwPowerCap   |======================          |
    3564.915     1365     989.4       47    SwPowerCap   |======================          |
    3615.125     1365     989.4       47    SwPowerCap   |======================          |
    3665.331     1342     991.3       47    SwPowerCap   |======================          |
    3715.485     1342     991.3       47    SwPowerCap   |======================          |
    3765.844     1335     989.2       47    SwPowerCap   |======================          |
    3816.055     1335     989.2       47    SwPowerCap   |======================          |
    3866.291     1372     988.5       47    SwPowerCap   |======================          |
    3917.481     1372     988.5       47    SwPowerCap   |======================          |
    3967.647     1305     989.8       47    SwPowerCap   |=====================           |
    4018.639     1305     989.8       47    SwPowerCap   |=====================           |
    4069.727     1305     989.4       47    SwPowerCap   |=====================           |
    4120.882     1305     989.4       47    SwPowerCap   |=====================           |
    4171.957     1365     988.6       47    SwPowerCap   |======================          |
    4223.052     1365     988.6       47    SwPowerCap   |======================          |
    4274.051     1357     988.7       47    SwPowerCap   |======================          |
    4325.096     1357     988.7       47    SwPowerCap   |======================          |
    4376.199     1372     988.4       48    SwPowerCap   |======================          |
    4427.165     1372     988.4       48    SwPowerCap   |======================          |
    4478.407     1372     989.4       48    SwPowerCap   |======================          |
    4529.597     1372     989.4       48    SwPowerCap   |======================          |
    4580.767     1365     989.9       48    SwPowerCap   |======================          |
    4631.902     1365     989.9       48    SwPowerCap   |======================          |
    4683.130     1342     989.5       48    SwPowerCap   |======================          |
    4734.266     1342     989.5       48    SwPowerCap   |======================          |
    4784.426     1327     990.9       48    SwPowerCap   |======================          |
    4835.360     1327     990.9       48    SwPowerCap   |======================          |
    4886.456     1335     990.1       47    SwPowerCap   |======================          |
    4937.510     1335     990.1       47    SwPowerCap   |======================          |
    4988.642     1372     989.2       48    SwPowerCap   |======================          |
Average Runtime: 6071.49 us
Average Throughput: 1448.75 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5093.427 ms (100 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5063 J (avg 994.1 W over window)
SM Clock: avg 1257.6 MHz sd 134.3 MHz min 1140 MHz max 1965 MHz
Power: avg 915.1 W min 228.38 W max 1025.75 W
Temp: avg 47.6 C min 32 C max 50 C
Throttle: SwPowerCap

Trace (100 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.721     1965     228.4       32          none   |================================|
      63.513     1965     252.8       33          none   |================================|
     114.496     1965     252.8       33          none   |================================|
     165.275     1552     356.6       43          none   |=========================       |
     216.321     1552     356.6       43          none   |=========================       |
     267.081     1320     436.8       43    SwPowerCap   |=====================           |
     318.274     1320     436.8       43    SwPowerCap   |=====================           |
     369.118     1282     520.0       45    SwPowerCap   |=====================           |
     419.391     1282     520.0       45    SwPowerCap   |=====================           |
     470.187     1275     598.0       45    SwPowerCap   |=====================           |
     520.398     1275     598.0       45    SwPowerCap   |=====================           |
     571.208     1140     670.7       45    SwPowerCap   |===================             |
     621.362     1140     670.7       45    SwPowerCap   |===================             |
     672.253     1177     742.2       46    SwPowerCap   |===================             |
     722.467     1177     742.2       46    SwPowerCap   |===================             |
     773.385     1237     817.1       46    SwPowerCap   |====================            |
     823.873     1237     817.1       46    SwPowerCap   |====================            |
     874.795     1237     890.7       47    SwPowerCap   |====================            |
     925.034     1237     890.7       47    SwPowerCap   |====================            |
     975.935     1237     965.8       47    SwPowerCap   |====================            |
    1026.069     1237     965.8       47    SwPowerCap   |====================            |
    1077.059     1215    1025.7       47    SwPowerCap   |====================            |
    1127.381     1230    1025.7       47    SwPowerCap   |====================            |
    1178.307     1230    1003.4       47    SwPowerCap   |====================            |
    1228.417     1230    1003.4       47    SwPowerCap   |====================            |
    1279.244     1230    1000.0       47    SwPowerCap   |====================            |
    1329.390     1237     996.0       47    SwPowerCap   |====================            |
    1380.114     1237     996.0       47    SwPowerCap   |====================            |
    1431.261     1222     991.6       48    SwPowerCap   |====================            |
    1482.047     1222     991.6       48    SwPowerCap   |====================            |
    1532.167     1230     992.1       48    SwPowerCap   |====================            |
    1582.955     1230     992.1       48    SwPowerCap   |====================            |
    1634.050     1230     995.9       48    SwPowerCap   |====================            |
    1684.854     1230     995.9       48    SwPowerCap   |====================            |
    1735.749     1230     996.9       48    SwPowerCap   |====================            |
    1786.749     1230     996.9       48    SwPowerCap   |====================            |
    1837.881     1222     996.5       48    SwPowerCap   |====================            |
    1888.972     1222     996.5       48    SwPowerCap   |====================            |
    1939.929     1215     995.5       48    SwPowerCap   |====================            |
    1991.059     1215     995.5       48    SwPowerCap   |====================            |
    2041.900     1230     995.0       48    SwPowerCap   |====================            |
    2092.838     1230     995.0       48    SwPowerCap   |====================            |
    2142.990     1230     995.1       48    SwPowerCap   |====================            |
    2194.056     1230     995.1       48    SwPowerCap   |====================            |
    2244.178     1222     996.3       48    SwPowerCap   |====================            |
    2295.356     1222     996.3       48    SwPowerCap   |====================            |
    2346.473     1222     996.3       48    SwPowerCap   |====================            |
    2396.630     1222     996.3       48    SwPowerCap   |====================            |
    2447.802     1230     996.6       49    SwPowerCap   |====================            |
    2497.949     1230     996.6       49    SwPowerCap   |====================            |
    2548.051     1222     996.5       48    SwPowerCap   |====================            |
    2598.269     1222     996.5       48    SwPowerCap   |====================            |
    2649.397     1230     996.7       49    SwPowerCap   |====================            |
    2700.496     1230     996.7       49    SwPowerCap   |====================            |
    2750.688     1237     996.9       49    SwPowerCap   |====================            |
    2801.694     1237     996.9       49    SwPowerCap   |====================            |
    2852.824     1237     996.7       49    SwPowerCap   |====================            |
    2903.877     1237     996.7       49    SwPowerCap   |====================            |
    2954.826     1230     997.1       49    SwPowerCap   |====================            |
    3005.642     1230     997.1       49    SwPowerCap   |====================            |
    3056.696     1230     997.1       49    SwPowerCap   |====================            |
    3107.808     1230     997.1       49    SwPowerCap   |====================            |
    3158.783     1222     997.4       49    SwPowerCap   |====================            |
    3209.858     1222     997.4       49    SwPowerCap   |====================            |
    3260.904     1222     996.7       49    SwPowerCap   |====================            |
    3311.928     1222     996.7       49    SwPowerCap   |====================            |
    3362.961     1222     996.5       49    SwPowerCap   |====================            |
    3413.969     1222     996.5       49    SwPowerCap   |====================            |
    3464.932     1230     996.7       49    SwPowerCap   |====================            |
    3515.949     1230     996.7       49    SwPowerCap   |====================            |
    3566.979     1237     996.5       49    SwPowerCap   |====================            |
    3618.030     1237     996.5       49    SwPowerCap   |====================            |
    3669.049     1222     996.3       49    SwPowerCap   |====================            |
    3720.154     1222     996.3       49    SwPowerCap   |====================            |
    3770.288     1230     995.9       49    SwPowerCap   |====================            |
    3820.467     1230     995.9       49    SwPowerCap   |====================            |
    3871.646     1222     995.9       49    SwPowerCap   |====================            |
    3922.766     1222     995.9       49    SwPowerCap   |====================            |
    3973.851     1230     995.9       49    SwPowerCap   |====================            |
    4024.551     1230     995.9       49    SwPowerCap   |====================            |
    4075.628     1230     995.7       49    SwPowerCap   |====================            |
    4126.708     1230     995.7       49    SwPowerCap   |====================            |
    4177.760     1222     996.0       50    SwPowerCap   |====================            |
    4228.937     1222     996.0       50    SwPowerCap   |====================            |
    4280.090     1230     996.3       50    SwPowerCap   |====================            |
    4330.348     1230     996.3       50    SwPowerCap   |====================            |
    4381.472     1222     996.4       50    SwPowerCap   |====================            |
    4432.615     1222     996.4       50    SwPowerCap   |====================            |
    4483.720     1237     996.4       50    SwPowerCap   |====================            |
    4534.859     1237     996.4       50    SwPowerCap   |====================            |
    4585.976     1222     996.8       50    SwPowerCap   |====================            |
    4637.044     1222     996.8       50    SwPowerCap   |====================            |
    4688.121     1230     997.2       50    SwPowerCap   |====================            |
    4738.387     1230     997.2       50    SwPowerCap   |====================            |
    4789.282     1222     997.1       50    SwPowerCap   |====================            |
    4839.427     1222     997.1       50    SwPowerCap   |====================            |
    4890.372     1230     997.2       50    SwPowerCap   |====================            |
    4940.586     1230     997.2       50    SwPowerCap   |====================            |
    4991.508     1222     997.2       50    SwPowerCap   |====================            |
    5042.268     1222     997.2       50    SwPowerCap   |====================            |
Average Runtime: 6125.38 us
Average Throughput: 1436.01 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5141.848 ms (101 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5107 J (avg 993.3 W over window)
SM Clock: avg 1351.9 MHz sd 108.4 MHz min 1290 MHz max 1965 MHz
Power: avg 910.1 W min 207.895 W max 1021.55 W
Temp: avg 45.8 C min 29 C max 48 C
Throttle: SwPowerCap

Trace (101 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.194     1965     207.9       29          none   |================================|
      62.802     1965     254.6       34          none   |================================|
     113.570     1965     254.6       34          none   |================================|
     164.411     1290     348.6       39    SwPowerCap   |=====================           |
     215.169     1290     348.6       39    SwPowerCap   |=====================           |
     265.943     1350     431.6       40    SwPowerCap   |======================          |
     316.860     1350     431.6       40    SwPowerCap   |======================          |
     367.618     1380     514.9       42    SwPowerCap   |======================          |
     418.571     1380     514.9       42    SwPowerCap   |======================          |
     469.329     1365     600.5       43    SwPowerCap   |======================          |
     520.362     1365     600.5       43    SwPowerCap   |======================          |
     571.068     1290     675.8       43    SwPowerCap   |=====================           |
     622.036     1290     675.8       43    SwPowerCap   |=====================           |
     672.743     1342     752.2       43    SwPowerCap   |======================          |
     723.834     1342     752.2       43    SwPowerCap   |======================          |
     774.502     1312     827.3       44    SwPowerCap   |=====================           |
     825.538     1312     827.3       44    SwPowerCap   |=====================           |
     876.232     1320     888.2       44    SwPowerCap   |=====================           |
     927.196     1320     888.2       44    SwPowerCap   |=====================           |
     977.910     1297     977.9       45    SwPowerCap   |=====================           |
    1028.415     1297     977.9       45    SwPowerCap   |=====================           |
    1079.234     1297    1021.6       45    SwPowerCap   |=====================           |
    1130.220     1297    1021.6       45    SwPowerCap   |=====================           |
    1181.048     1335     996.7       45    SwPowerCap   |======================          |
    1232.081     1335     996.7       45    SwPowerCap   |======================          |
    1282.813     1335     996.1       45    SwPowerCap   |======================          |
    1333.039     1335     996.1       45    SwPowerCap   |======================          |
    1383.966     1335     989.6       46    SwPowerCap   |======================          |
    1435.072     1335     989.6       46    SwPowerCap   |======================          |
    1485.902     1335     984.2       46    SwPowerCap   |======================          |
    1536.112     1335     984.2       46    SwPowerCap   |======================          |
    1586.946     1320     987.0       46    SwPowerCap   |=====================           |
    1637.242     1320     987.0       46    SwPowerCap   |=====================           |
    1688.131     1335     989.4       46    SwPowerCap   |======================          |
    1738.235     1335     989.4       46    SwPowerCap   |======================          |
    1789.071     1335     988.6       46    SwPowerCap   |======================          |
    1840.164     1335     988.6       46    SwPowerCap   |======================          |
    1891.072     1335     987.2       46    SwPowerCap   |======================          |
    1942.172     1335     987.2       46    SwPowerCap   |======================          |
    1992.983     1335     985.7       46    SwPowerCap   |======================          |
    2043.218     1350     985.6       47    SwPowerCap   |======================          |
    2094.062     1350     985.6       47    SwPowerCap   |======================          |
    2145.170     1350     988.0       47    SwPowerCap   |======================          |
    2196.004     1350     988.0       47    SwPowerCap   |======================          |
    2247.061     1335     987.4       46    SwPowerCap   |======================          |
    2297.873     1335     987.4       46    SwPowerCap   |======================          |
    2348.014     1335     987.3       47    SwPowerCap   |======================          |
    2398.938     1335     987.3       47    SwPowerCap   |======================          |
    2450.026     1335     987.7       47    SwPowerCap   |======================          |
    2500.872     1335     987.7       47    SwPowerCap   |======================          |
    2550.994     1335     987.3       47    SwPowerCap   |======================          |
    2601.700     1335     987.3       47    SwPowerCap   |======================          |
    2652.770     1335     987.6       47    SwPowerCap   |======================          |
    2703.455     1335     987.6       47    SwPowerCap   |======================          |
    2754.455     1350     988.5       47    SwPowerCap   |======================          |
    2805.243     1350     988.5       47    SwPowerCap   |======================          |
    2856.215     1305     990.6       47    SwPowerCap   |=====================           |
    2907.014     1305     990.6       47    SwPowerCap   |=====================           |
    2957.880     1335     990.8       47    SwPowerCap   |======================          |
    3007.974     1335     990.8       47    SwPowerCap   |======================          |
    3059.029     1335     990.5       47    SwPowerCap   |======================          |
    3109.752     1335     990.5       47    SwPowerCap   |======================          |
    3160.758     1335     989.7       47    SwPowerCap   |======================          |
    3211.448     1335     989.7       47    SwPowerCap   |======================          |
    3262.468     1335     990.0       47    SwPowerCap   |======================          |
    3313.173     1335     990.0       47    SwPowerCap   |======================          |
    3364.218     1335     990.3       47    SwPowerCap   |======================          |
    3415.072     1335     990.3       47    SwPowerCap   |======================          |
    3465.186     1335     990.3       47    SwPowerCap   |======================          |
    3515.949     1335     990.3       47    SwPowerCap   |======================          |
    3567.016     1335     990.0       47    SwPowerCap   |======================          |
    3617.735     1335     990.0       47    SwPowerCap   |======================          |
    3668.848     1335     990.1       48    SwPowerCap   |======================          |
    3719.632     1335     990.1       48    SwPowerCap   |======================          |
    3770.632     1335     989.7       47    SwPowerCap   |======================          |
    3821.410     1335     989.7       47    SwPowerCap   |======================          |
    3872.405     1335     987.2       48    SwPowerCap   |======================          |
    3923.185     1335     987.2       48    SwPowerCap   |======================          |
    3974.094     1335     987.2       48    SwPowerCap   |======================          |
    4024.773     1335     987.2       48    SwPowerCap   |======================          |
    4075.786     1335     987.3       48    SwPowerCap   |======================          |
    4126.605     1335     987.3       48    SwPowerCap   |======================          |
    4177.661     1335     987.5       48    SwPowerCap   |======================          |
    4228.401     1335     987.5       48    SwPowerCap   |======================          |
    4279.463     1335     987.1       48    SwPowerCap   |======================          |
    4330.244     1335     987.1       48    SwPowerCap   |======================          |
    4380.530     1335     987.3       48    SwPowerCap   |======================          |
    4431.341     1335     987.3       48    SwPowerCap   |======================          |
    4482.404     1335     986.7       48    SwPowerCap   |======================          |
    4533.161     1335     986.7       48    SwPowerCap   |======================          |
    4583.337     1350     987.8       48    SwPowerCap   |======================          |
    4634.178     1350     987.8       48    SwPowerCap   |======================          |
    4685.235     1335     989.0       48    SwPowerCap   |======================          |
    4736.086     1335     989.0       48    SwPowerCap   |======================          |
    4786.200     1335     989.4       48    SwPowerCap   |======================          |
    4837.076     1335     989.4       48    SwPowerCap   |======================          |
    4888.085     1335     989.2       48    SwPowerCap   |======================          |
    4939.025     1335     989.2       48    SwPowerCap   |======================          |
    4989.159     1335     989.0       48    SwPowerCap   |======================          |
    5039.660     1335     989.0       48    SwPowerCap   |======================          |
    5090.856     1335     988.8       48    SwPowerCap   |======================          |
Average Runtime: 6169.51 us
Average Throughput: 1425.74 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5134.701 ms (101 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5130 J (avg 999.2 W over window)
SM Clock: avg 1341.3 MHz sd 116.7 MHz min 1170 MHz max 1965 MHz
Power: avg 915.3 W min 237.035 W max 1024.2 W
Temp: avg 54.2 C min 37 C max 57 C
Throttle: SwPowerCap

Trace (101 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.699     1965     237.0       37          none   |================================|
      59.681     1965     260.9       37          none   |================================|
     110.733     1965     260.9       37          none   |================================|
     161.171     1507     368.5       48    SwPowerCap   |=========================       |
     211.852     1507     368.5       48    SwPowerCap   |=========================       |
     262.927     1357     460.9       49    SwPowerCap   |======================          |
     313.862     1357     460.9       49    SwPowerCap   |======================          |
     363.997     1350     539.3       50    SwPowerCap   |======================          |
     415.906     1350     539.3       50    SwPowerCap   |======================          |
     466.214     1387     619.2       52    SwPowerCap   |=======================         |
     517.190     1387     619.2       52    SwPowerCap   |=======================         |
     567.563     1237     679.3       52    SwPowerCap   |====================            |
     618.492     1237     679.3       52    SwPowerCap   |====================            |
     668.932     1170     747.5       51    SwPowerCap   |===================             |
     719.748     1170     747.5       51    SwPowerCap   |===================             |
     769.957     1237     835.9       52    SwPowerCap   |====================            |
     820.804     1237     835.9       52    SwPowerCap   |====================            |
     871.073     1305     893.1       53    SwPowerCap   |=====================           |
     922.035     1305     893.1       53    SwPowerCap   |=====================           |
     972.337     1305     966.7       53    SwPowerCap   |=====================           |
    1022.968     1305     966.7       53    SwPowerCap   |=====================           |
    1073.336     1312    1024.2       53    SwPowerCap   |=====================           |
    1124.307     1312    1024.2       53    SwPowerCap   |=====================           |
    1174.657     1305    1001.0       54    SwPowerCap   |=====================           |
    1225.524     1305    1001.0       54    SwPowerCap   |=====================           |
    1275.761     1312     998.8       54    SwPowerCap   |=====================           |
    1326.708     1312     998.8       54    SwPowerCap   |=====================           |
    1377.036     1290     995.2       54    SwPowerCap   |=====================           |
    1427.992     1290     995.2       54    SwPowerCap   |=====================           |
    1478.420     1275     989.7       54    SwPowerCap   |=====================           |
    1529.289     1275     989.7       54    SwPowerCap   |=====================           |
    1579.646     1305     986.4       54    SwPowerCap   |=====================           |
    1630.441     1305     986.4       54    SwPowerCap   |=====================           |
    1681.581     1320     993.4       54    SwPowerCap   |=====================           |
    1732.342     1320     993.4       54    SwPowerCap   |=====================           |
    1782.512     1297     993.7       54    SwPowerCap   |=====================           |
    1833.315     1297     993.7       54    SwPowerCap   |=====================           |
    1884.445     1312     994.1       54    SwPowerCap   |=====================           |
    1935.357     1312     994.1       54    SwPowerCap   |=====================           |
    1985.510     1312     993.7       55    SwPowerCap   |=====================           |
    2036.629     1312     993.7       55    SwPowerCap   |=====================           |
    2086.968     1335     992.5       55    SwPowerCap   |======================          |
    2137.823     1335     992.5       55    SwPowerCap   |======================          |
    2188.215     1335     990.2       55    SwPowerCap   |======================          |
    2239.164     1335     990.2       55    SwPowerCap   |======================          |
    2289.588     1327     988.7       55    SwPowerCap   |======================          |
    2340.471     1327     988.7       55    SwPowerCap   |======================          |
    2390.814     1327     988.9       55    SwPowerCap   |======================          |
    2441.780     1327     988.9       55    SwPowerCap   |======================          |
    2492.099     1327     989.4       55    SwPowerCap   |======================          |
    2543.080     1327     989.4       55    SwPowerCap   |======================          |
    2593.541     1327     990.3       55    SwPowerCap   |======================          |
    2644.483     1327     990.3       55    SwPowerCap   |======================          |
    2694.880     1335     990.0       55    SwPowerCap   |======================          |
    2745.830     1327     990.0       55    SwPowerCap   |======================          |
    2796.135     1327     990.2       56    SwPowerCap   |======================          |
    2846.896     1327     990.2       56    SwPowerCap   |======================          |
    2897.047     1327     991.4       56    SwPowerCap   |======================          |
    2947.989     1327     991.5       56    SwPowerCap   |======================          |
    2999.127     1327     991.5       56    SwPowerCap   |======================          |
    3049.589     1342     992.3       56    SwPowerCap   |======================          |
    3100.762     1342     992.3       56    SwPowerCap   |======================          |
    3151.629     1327     992.2       56    SwPowerCap   |======================          |
    3202.039     1327     992.2       56    SwPowerCap   |======================          |
    3252.995     1335     992.2       56    SwPowerCap   |======================          |
    3303.430     1335     992.2       56    SwPowerCap   |======================          |
    3354.329     1335     992.3       56    SwPowerCap   |======================          |
    3404.808     1335     992.3       56    SwPowerCap   |======================          |
    3455.764     1327     992.7       56    SwPowerCap   |======================          |
    3506.177     1327     992.7       56    SwPowerCap   |======================          |
    3557.065     1335     992.9       56    SwPowerCap   |======================          |
    3607.397     1335     992.9       56    SwPowerCap   |======================          |
    3658.288     1327     992.6       56    SwPowerCap   |======================          |
    3708.761     1327     992.6       56    SwPowerCap   |======================          |
    3759.667     1327     992.0       56    SwPowerCap   |======================          |
    3810.033     1327     992.0       56    SwPowerCap   |======================          |
    3860.908     1335     991.6       56    SwPowerCap   |======================          |
    3911.207     1335     991.6       56    SwPowerCap   |======================          |
    3962.007     1327     992.5       56    SwPowerCap   |======================          |
    4012.672     1327     992.5       56    SwPowerCap   |======================          |
    4063.509     1350     993.4       56    SwPowerCap   |======================          |
    4114.541     1350     993.4       56    SwPowerCap   |======================          |
    4165.397     1320     993.4       56    SwPowerCap   |=====================           |
    4216.396     1320     993.4       56    SwPowerCap   |=====================           |
    4267.269     1327     992.9       57    SwPowerCap   |======================          |
    4318.309     1327     992.9       57    SwPowerCap   |======================          |
    4369.242     1327     992.9       57    SwPowerCap   |======================          |
    4420.364     1327     992.9       57    SwPowerCap   |======================          |
    4471.434     1327     992.6       57    SwPowerCap   |======================          |
    4522.518     1327     992.6       57    SwPowerCap   |======================          |
    4573.634     1327     992.8       57    SwPowerCap   |======================          |
    4624.637     1327     992.8       57    SwPowerCap   |======================          |
    4675.677     1335     993.5       57    SwPowerCap   |======================          |
    4726.659     1335     993.5       57    SwPowerCap   |======================          |
    4777.493     1312     993.7       57    SwPowerCap   |=====================           |
    4828.449     1312     993.7       57    SwPowerCap   |=====================           |
    4879.405     1335     993.9       57    SwPowerCap   |======================          |
    4930.455     1335     993.9       57    SwPowerCap   |======================          |
    4981.416     1327     993.6       57    SwPowerCap   |======================          |
    5032.025     1327     993.6       57    SwPowerCap   |======================          |
    5083.154     1327     993.6       57    SwPowerCap   |======================          |
Average Runtime: 6135.72 us
Average Throughput: 1433.59 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5145.160 ms (101 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5117 J (avg 994.7 W over window)
SM Clock: avg 1348.1 MHz sd 109.2 MHz min 1312 MHz max 1965 MHz
Power: avg 909.7 W min 211.238 W max 1013.19 W
Temp: avg 57.0 C min 41 C max 59 C
Throttle: SwPowerCap

Trace (101 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.225     1965     211.2       41          none   |================================|
      57.695     1965     228.7       41          none   |================================|
     108.537     1965     228.7       41          none   |================================|
     159.386     1372     320.2       51          none   |======================          |
     210.369     1372     320.2       51          none   |======================          |
     261.081     1380     409.5       53    SwPowerCap   |======================          |
     312.135     1380     409.5       53    SwPowerCap   |======================          |
     362.877     1380     492.3       54    SwPowerCap   |======================          |
     412.961     1380     492.3       54    SwPowerCap   |======================          |
     463.747     1372     574.9       55    SwPowerCap   |======================          |
     513.870     1372     574.9       55    SwPowerCap   |======================          |
     564.636     1312     646.2       55    SwPowerCap   |=====================           |
     615.769     1312     646.2       55    SwPowerCap   |=====================           |
     666.550     1327     721.2       55    SwPowerCap   |======================          |
     716.819     1327     721.2       55    SwPowerCap   |======================          |
     767.615     1327     807.1       56    SwPowerCap   |======================          |
     817.757     1327     807.1       56    SwPowerCap   |======================          |
     868.615     1335     881.7       56    SwPowerCap   |======================          |
     918.722     1335     881.7       56    SwPowerCap   |======================          |
     969.607     1335     954.6       56    SwPowerCap   |======================          |
    1020.435     1335     954.6       56    SwPowerCap   |======================          |
    1071.270     1335    1013.2       57    SwPowerCap   |======================          |
    1122.363     1335    1013.2       57    SwPowerCap   |======================          |
    1173.175     1335    1003.5       57    SwPowerCap   |======================          |
    1223.361     1335    1003.5       57    SwPowerCap   |======================          |
    1274.172     1335    1001.6       57    SwPowerCap   |======================          |
    1324.270     1335    1001.6       57    SwPowerCap   |======================          |
    1375.184     1335     997.7       57    SwPowerCap   |======================          |
    1426.302     1312     997.7       57    SwPowerCap   |=====================           |
    1477.175     1312     993.9       57    SwPowerCap   |=====================           |
    1527.290     1312     989.0       57    SwPowerCap   |=====================           |
    1578.061     1312     989.0       57    SwPowerCap   |=====================           |
    1629.177     1335     992.3       57    SwPowerCap   |======================          |
    1679.947     1335     992.3       57    SwPowerCap   |======================          |
    1730.948     1335     994.5       57    SwPowerCap   |======================          |
    1781.816     1335     994.5       57    SwPowerCap   |======================          |
    1832.897     1327     994.7       57    SwPowerCap   |======================          |
    1883.848     1327     994.7       57    SwPowerCap   |======================          |
    1934.927     1335     994.7       58    SwPowerCap   |======================          |
    1985.905     1335     994.7       58    SwPowerCap   |======================          |
    2036.180     1312     994.5       58    SwPowerCap   |=====================           |
    2087.242     1312     994.5       58    SwPowerCap   |=====================           |
    2138.153     1335     994.0       58    SwPowerCap   |======================          |
    2189.269     1335     994.0       58    SwPowerCap   |======================          |
    2240.228     1312     994.1       58    SwPowerCap   |=====================           |
    2291.253     1312     994.1       58    SwPowerCap   |=====================           |
    2342.216     1327     994.5       58    SwPowerCap   |======================          |
    2393.268     1327     994.5       58    SwPowerCap   |======================          |
    2444.305     1327     994.4       58    SwPowerCap   |======================          |
    2495.325     1327     994.4       58    SwPowerCap   |======================          |
    2546.444     1335     995.0       58    SwPowerCap   |======================          |
    2597.405     1335     995.0       58    SwPowerCap   |======================          |
    2648.436     1312     994.9       58    SwPowerCap   |=====================           |
    2699.368     1312     994.9       58    SwPowerCap   |=====================           |
    2750.385     1312     994.4       58    SwPowerCap   |=====================           |
    2801.351     1312     994.4       58    SwPowerCap   |=====================           |
    2852.375     1327     994.3       58    SwPowerCap   |======================          |
    2903.275     1327     994.3       58    SwPowerCap   |======================          |
    2954.252     1312     994.5       58    SwPowerCap   |=====================           |
    3004.322     1312     994.5       58    SwPowerCap   |=====================           |
    3055.124     1335     994.4       58    SwPowerCap   |======================          |
    3106.192     1335     994.4       58    SwPowerCap   |======================          |
    3157.126     1327     993.3       58    SwPowerCap   |======================          |
    3208.230     1327     993.3       58    SwPowerCap   |======================          |
    3259.123     1312     993.0       58    SwPowerCap   |=====================           |
    3310.118     1312     993.0       58    SwPowerCap   |=====================           |
    3361.087     1312     992.9       58    SwPowerCap   |=====================           |
    3412.076     1312     992.9       58    SwPowerCap   |=====================           |
    3463.097     1327     992.5       58    SwPowerCap   |======================          |
    3514.051     1327     992.5       58    SwPowerCap   |======================          |
    3565.152     1327     993.1       58    SwPowerCap   |======================          |
    3616.140     1327     993.1       58    SwPowerCap   |======================          |
    3667.156     1335     993.4       59    SwPowerCap   |======================          |
    3718.049     1335     993.4       59    SwPowerCap   |======================          |
    3769.100     1312     993.1       59    SwPowerCap   |=====================           |
    3820.069     1312     993.1       59    SwPowerCap   |=====================           |
    3871.072     1335     993.4       59    SwPowerCap   |======================          |
    3922.036     1335     993.4       59    SwPowerCap   |======================          |
    3973.026     1312     993.1       59    SwPowerCap   |=====================           |
    4024.086     1312     993.1       59    SwPowerCap   |=====================           |
    4075.043     1335     993.7       59    SwPowerCap   |======================          |
    4126.042     1327     993.7       59    SwPowerCap   |======================          |
    4177.011     1327     994.4       59    SwPowerCap   |======================          |
    4228.036     1335     994.7       59    SwPowerCap   |======================          |
    4279.065     1335     994.7       59    SwPowerCap   |======================          |
    4330.096     1327     994.5       59    SwPowerCap   |======================          |
    4381.152     1327     994.5       59    SwPowerCap   |======================          |
    4432.142     1327     995.0       59    SwPowerCap   |======================          |
    4483.211     1327     995.0       59    SwPowerCap   |======================          |
    4534.222     1312     995.0       59    SwPowerCap   |=====================           |
    4585.254     1312     995.0       59    SwPowerCap   |=====================           |
    4636.249     1335     995.2       59    SwPowerCap   |======================          |
    4687.246     1335     995.2       59    SwPowerCap   |======================          |
    4738.128     1327     994.8       59    SwPowerCap   |======================          |
    4789.117     1327     994.8       59    SwPowerCap   |======================          |
    4840.065     1312     995.1       59    SwPowerCap   |=====================           |
    4890.940     1312     995.1       59    SwPowerCap   |=====================           |
    4941.867     1312     994.9       59    SwPowerCap   |=====================           |
    4992.759     1312     994.9       59    SwPowerCap   |=====================           |
    5043.098     1335     994.6       59    SwPowerCap   |======================          |
    5094.081     1335     994.6       59    SwPowerCap   |======================          |
Average Runtime: 6144.37 us
Average Throughput: 1431.57 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5121.539 ms (101 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5053 J (avg 986.8 W over window)
SM Clock: avg 1264.6 MHz sd 131.6 MHz min 1170 MHz max 1965 MHz
Power: avg 914.0 W min 225.663 W max 1027.11 W
Temp: avg 52.2 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (101 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.293     1965     225.7       35          none   |================================|
      53.520     1965     247.6       42          none   |================================|
     103.577     1965     247.6       42          none   |================================|
     154.371     1545     356.5       47          none   |=========================       |
     204.473     1545     356.5       47          none   |=========================       |
     255.360     1215     441.1       47    SwPowerCap   |====================            |
     305.706     1215     441.1       47    SwPowerCap   |====================            |
     356.599     1335     524.2       49    SwPowerCap   |======================          |
     406.862     1335     524.2       49    SwPowerCap   |======================          |
     457.749     1245     603.6       50    SwPowerCap   |====================            |
     508.061     1245     603.6       50    SwPowerCap   |====================            |
     558.949     1170     673.5       49    SwPowerCap   |===================             |
     609.354     1170     673.5       49    SwPowerCap   |===================             |
     660.250     1185     745.2       50    SwPowerCap   |===================             |
     710.524     1185     745.2       50    SwPowerCap   |===================             |
     761.404     1237     818.9       51    SwPowerCap   |====================            |
     811.623     1237     818.9       51    SwPowerCap   |====================            |
     862.422     1237     893.5       52    SwPowerCap   |====================            |
     912.682     1237     893.5       52    SwPowerCap   |====================            |
     963.498     1237     968.3       52    SwPowerCap   |====================            |
    1014.367     1237     968.3       52    SwPowerCap   |====================            |
    1065.158     1260    1027.1       52    SwPowerCap   |=====================           |
    1115.377     1260    1027.1       52    SwPowerCap   |=====================           |
    1166.189     1245    1006.0       53    SwPowerCap   |====================            |
    1216.442     1245    1006.0       53    SwPowerCap   |====================            |
    1267.332     1222     993.7       53    SwPowerCap   |====================            |
    1317.602     1222     993.7       53    SwPowerCap   |====================            |
    1368.516     1230     988.0       53    SwPowerCap   |====================            |
    1418.901     1230     988.0       53    SwPowerCap   |====================            |
    1469.849     1237     984.7       53    SwPowerCap   |====================            |
    1520.276     1237     984.7       53    SwPowerCap   |====================            |
    1571.081     1237     988.6       53    SwPowerCap   |====================            |
    1621.322     1237     988.6       53    SwPowerCap   |====================            |
    1672.143     1215     991.9       53    SwPowerCap   |====================            |
    1722.312     1215     991.9       53    SwPowerCap   |====================            |
    1773.083     1237     992.9       53    SwPowerCap   |====================            |
    1823.226     1237     992.9       53    SwPowerCap   |====================            |
    1873.928     1237     993.0       53    SwPowerCap   |====================            |
    1924.014     1237     993.0       53    SwPowerCap   |====================            |
    1974.721     1237     993.1       53    SwPowerCap   |====================            |
    2025.102     1237     993.1       53    SwPowerCap   |====================            |
    2075.924     1237     991.9       53    SwPowerCap   |====================            |
    2126.043     1237     991.9       53    SwPowerCap   |====================            |
    2176.866     1215     991.9       53    SwPowerCap   |====================            |
    2227.161     1215     991.9       53    SwPowerCap   |====================            |
    2278.052     1237     992.2       53    SwPowerCap   |====================            |
    2328.452     1237     992.2       53    SwPowerCap   |====================            |
    2379.380     1245     992.7       53    SwPowerCap   |====================            |
    2429.695     1245     992.7       53    SwPowerCap   |====================            |
    2480.563     1230     992.5       53    SwPowerCap   |====================            |
    2530.896     1230     992.5       53    SwPowerCap   |====================            |
    2581.759     1237     993.4       53    SwPowerCap   |====================            |
    2632.095     1237     993.4       53    SwPowerCap   |====================            |
    2683.024     1237     992.9       53    SwPowerCap   |====================            |
    2733.276     1237     992.9       53    SwPowerCap   |====================            |
    2784.081     1230     993.2       53    SwPowerCap   |====================            |
    2834.242     1230     993.2       53    SwPowerCap   |====================            |
    2885.005     1237     993.9       53    SwPowerCap   |====================            |
    2935.243     1252     993.9       53    SwPowerCap   |====================            |
    2986.045     1252     993.7       53    SwPowerCap   |====================            |
    3036.387     1260     995.1       53    SwPowerCap   |=====================           |
    3087.133     1260     995.1       53    SwPowerCap   |=====================           |
    3137.327     1230     994.4       53    SwPowerCap   |====================            |
    3188.189     1230     994.4       53    SwPowerCap   |====================            |
    3238.314     1237     993.7       53    SwPowerCap   |====================            |
    3289.232     1237     993.7       53    SwPowerCap   |====================            |
    3339.562     1237     993.6       53    SwPowerCap   |====================            |
    3390.491     1237     993.6       53    SwPowerCap   |====================            |
    3440.775     1230     993.7       53    SwPowerCap   |====================            |
    3491.676     1230     993.7       53    SwPowerCap   |====================            |
    3541.930     1230     993.9       53    SwPowerCap   |====================            |
    3592.808     1230     993.9       53    SwPowerCap   |====================            |
    3642.969     1222     994.1       53    SwPowerCap   |====================            |
    3693.832     1222     994.1       53    SwPowerCap   |====================            |
    3744.869     1207     994.1       53    SwPowerCap   |====================            |
    3795.748     1207     994.1       53    SwPowerCap   |====================            |
    3846.745     1230     993.3       54    SwPowerCap   |====================            |
    3897.733     1230     993.3       54    SwPowerCap   |====================            |
    3948.797     1215     994.1       53    SwPowerCap   |====================            |
    3999.685     1215     994.1       53    SwPowerCap   |====================            |
    4049.805     1237     993.4       54    SwPowerCap   |====================            |
    4100.751     1237     993.4       54    SwPowerCap   |====================            |
    4151.793     1252     993.0       54    SwPowerCap   |====================            |
    4202.788     1252     993.0       54    SwPowerCap   |====================            |
    4253.893     1237     994.2       53    SwPowerCap   |====================            |
    4304.931     1237     994.2       53    SwPowerCap   |====================            |
    4355.982     1245     994.1       54    SwPowerCap   |====================            |
    4407.078     1245     994.1       54    SwPowerCap   |====================            |
    4458.154     1260     994.4       54    SwPowerCap   |=====================           |
    4509.181     1260     994.4       54    SwPowerCap   |=====================           |
    4560.226     1252     994.5       54    SwPowerCap   |====================            |
    4611.247     1252     994.5       54    SwPowerCap   |====================            |
    4662.276     1252     994.7       54    SwPowerCap   |====================            |
    4713.342     1252     994.7       54    SwPowerCap   |====================            |
    4764.312     1252     994.5       54    SwPowerCap   |====================            |
    4815.242     1252     994.5       54    SwPowerCap   |====================            |
    4866.265     1252     995.0       54    SwPowerCap   |====================            |
    4917.297     1252     995.0       54    SwPowerCap   |====================            |
    4968.351     1252     994.9       54    SwPowerCap   |====================            |
    5019.301     1252     994.9       54    SwPowerCap   |====================            |
    5070.413     1252     995.3       54    SwPowerCap   |====================            |
Average Runtime: 6106.35 us
Average Throughput: 1440.48 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5090.483 ms (100 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5056 J (avg 993.3 W over window)
SM Clock: avg 1369.1 MHz sd 107.0 MHz min 1230 MHz max 1965 MHz
Power: avg 909.7 W min 208.456 W max 1017.27 W
Temp: avg 53.7 C min 35 C max 56 C
Throttle: SwPowerCap

Trace (100 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.241     1965     208.5       35          none   |================================|
      53.917     1965     220.5       35          none   |================================|
     104.798     1965     220.5       35          none   |================================|
     154.870     1357     317.0       44    SwPowerCap   |======================          |
     205.744     1357     317.0       44    SwPowerCap   |======================          |
     256.870     1365     400.7       46    SwPowerCap   |======================          |
     307.940     1365     400.7       46    SwPowerCap   |======================          |
     359.009     1387     485.3       48    SwPowerCap   |=======================         |
     410.042     1387     485.3       48    SwPowerCap   |=======================         |
     461.038     1372     569.7       50    SwPowerCap   |======================          |
     512.056     1372     569.7       50    SwPowerCap   |======================          |
     563.081     1305     642.1       51    SwPowerCap   |=====================           |
     614.087     1230     642.1       51    SwPowerCap   |====================            |
     665.181     1230     727.6       50    SwPowerCap   |====================            |
     716.168     1305     801.2       51    SwPowerCap   |=====================           |
     767.265     1305     801.2       51    SwPowerCap   |=====================           |
     818.316     1327     873.6       52    SwPowerCap   |======================          |
     869.387     1327     873.6       52    SwPowerCap   |======================          |
     920.488     1342     949.1       53    SwPowerCap   |======================          |
     971.537     1342     949.1       53    SwPowerCap   |======================          |
    1022.538     1357    1017.3       53    SwPowerCap   |======================          |
    1073.520     1357    1017.3       53    SwPowerCap   |======================          |
    1124.573     1342    1000.9       54    SwPowerCap   |======================          |
    1175.614     1342    1000.9       54    SwPowerCap   |======================          |
    1226.630     1342     996.6       54    SwPowerCap   |======================          |
    1277.716     1342     996.6       54    SwPowerCap   |======================          |
    1328.793     1335     992.6       55    SwPowerCap   |======================          |
    1379.892     1335     992.6       55    SwPowerCap   |======================          |
    1431.011     1357     988.4       55    SwPowerCap   |======================          |
    1482.154     1357     988.4       55    SwPowerCap   |======================          |
    1533.270     1357     986.6       55    SwPowerCap   |======================          |
    1584.317     1357     986.6       55    SwPowerCap   |======================          |
    1635.359     1357     990.9       55    SwPowerCap   |======================          |
    1686.412     1357     990.9       55    SwPowerCap   |======================          |
    1737.408     1357     993.6       56    SwPowerCap   |======================          |
    1788.496     1357     993.6       56    SwPowerCap   |======================          |
    1839.615     1357     995.5       56    SwPowerCap   |======================          |
    1889.813     1357     995.5       56    SwPowerCap   |======================          |
    1939.908     1357     995.0       56    SwPowerCap   |======================          |
    1990.937     1357     995.0       56    SwPowerCap   |======================          |
    2041.167     1357     994.3       56    SwPowerCap   |======================          |
    2092.170     1357     994.3       56    SwPowerCap   |======================          |
    2143.151     1357     994.9       56    SwPowerCap   |======================          |
    2194.153     1357     994.9       56    SwPowerCap   |======================          |
    2245.075     1342     995.5       56    SwPowerCap   |======================          |
    2296.037     1342     995.5       56    SwPowerCap   |======================          |
    2346.953     1357     994.7       56    SwPowerCap   |======================          |
    2397.895     1357     994.7       56    SwPowerCap   |======================          |
    2448.807     1350     993.6       56    SwPowerCap   |======================          |
    2499.756     1350     993.6       56    SwPowerCap   |======================          |
    2550.729     1357     993.4       56    SwPowerCap   |======================          |
    2601.658     1357     993.4       56    SwPowerCap   |======================          |
    2652.703     1357     993.2       56    SwPowerCap   |======================          |
    2703.754     1357     993.2       56    SwPowerCap   |======================          |
    2754.729     1357     993.2       56    SwPowerCap   |======================          |
    2805.692     1357     993.2       56    SwPowerCap   |======================          |
    2856.758     1357     992.5       56    SwPowerCap   |======================          |
    2907.785     1357     992.5       56    SwPowerCap   |======================          |
    2958.728     1357     992.3       56    SwPowerCap   |======================          |
    3009.622     1357     992.3       56    SwPowerCap   |======================          |
    3060.606     1357     992.0       56    SwPowerCap   |======================          |
    3111.554     1357     992.0       56    SwPowerCap   |======================          |
    3162.447     1357     991.9       56    SwPowerCap   |======================          |
    3213.298     1357     991.9       56    SwPowerCap   |======================          |
    3264.224     1357     991.9       56    SwPowerCap   |======================          |
    3315.020     1357     991.9       56    SwPowerCap   |======================          |
    3365.983     1357     991.5       56    SwPowerCap   |======================          |
    3416.715     1357     992.2       56    SwPowerCap   |======================          |
    3467.832     1357     992.2       56    SwPowerCap   |======================          |
    3518.614     1357     992.1       55    SwPowerCap   |======================          |
    3568.802     1357     992.1       55    SwPowerCap   |======================          |
    3619.576     1357     992.3       55    SwPowerCap   |======================          |
    3669.748     1357     992.3       55    SwPowerCap   |======================          |
    3720.408     1357     992.7       55    SwPowerCap   |======================          |
    3770.626     1357     992.7       55    SwPowerCap   |======================          |
    3821.406     1357     993.2       55    SwPowerCap   |======================          |
    3871.622     1357     993.2       55    SwPowerCap   |======================          |
    3922.456     1357     993.3       55    SwPowerCap   |======================          |
    3972.668     1357     993.3       55    SwPowerCap   |======================          |
    4023.510     1357     993.6       55    SwPowerCap   |======================          |
    4074.633     1357     993.6       55    SwPowerCap   |======================          |
    4125.495     1357     993.8       55    SwPowerCap   |======================          |
    4175.592     1357     993.8       55    SwPowerCap   |======================          |
    4226.464     1357     994.1       55    SwPowerCap   |======================          |
    4277.555     1357     994.1       55    SwPowerCap   |======================          |
    4328.402     1357     994.5       55    SwPowerCap   |======================          |
    4379.518     1357     994.5       55    SwPowerCap   |======================          |
    4430.391     1357     994.4       55    SwPowerCap   |======================          |
    4481.462     1357     994.4       55    SwPowerCap   |======================          |
    4532.348     1357     994.5       55    SwPowerCap   |======================          |
    4582.456     1357     994.5       55    SwPowerCap   |======================          |
    4633.280     1357     994.3       55    SwPowerCap   |======================          |
    4683.502     1357     994.3       55    SwPowerCap   |======================          |
    4734.365     1357     994.2       55    SwPowerCap   |======================          |
    4784.431     1357     994.2       55    SwPowerCap   |======================          |
    4835.240     1320     993.3       55    SwPowerCap   |=====================           |
    4886.292     1320     993.3       55    SwPowerCap   |=====================           |
    4937.055     1357     992.4       55    SwPowerCap   |======================          |
    4988.108     1357     992.4       55    SwPowerCap   |======================          |
    5039.232     1357     992.7       56    SwPowerCap   |======================          |
Average Runtime: 6071.2 us
Average Throughput: 1448.82 TFLOP/s
```

```
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Window: 5133.654 ms (101 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 5124 J (avg 998.3 W over window)
SM Clock: avg 1289.9 MHz sd 120.8 MHz min 1207 MHz max 1965 MHz
Power: avg 914.9 W min 208.477 W max 1027.07 W
Temp: avg 49.9 C min 34 C max 52 C
Throttle: SwPowerCap

Trace (101 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.214     1965     208.5       34          none   |================================|
      58.347     1965     255.7       34          none   |================================|
     109.232     1965     255.7       34          none   |================================|
     159.425     1237     349.8       44    SwPowerCap   |====================            |
     210.253     1237     349.8       44    SwPowerCap   |====================            |
     261.325     1357     431.6       46    SwPowerCap   |======================          |
     312.122     1357     431.6       46    SwPowerCap   |======================          |
     362.242     1365     516.4       47    SwPowerCap   |======================          |
     413.053     1365     516.4       47    SwPowerCap   |======================          |
     463.146     1342     600.8       48    SwPowerCap   |======================          |
     513.908     1342     600.8       48    SwPowerCap   |======================          |
     564.240     1207     678.7       49    SwPowerCap   |====================            |
     615.069     1207     678.7       49    SwPowerCap   |====================            |
     665.435     1237     755.4       49    SwPowerCap   |====================            |
     716.290     1237     755.4       49    SwPowerCap   |====================            |
     766.649     1252     821.8       49    SwPowerCap   |====================            |
     817.589     1252     821.8       49    SwPowerCap   |====================            |
     867.949     1260     907.0       49    SwPowerCap   |=====================           |
     918.901     1260     907.0       49    SwPowerCap   |=====================           |
     970.014     1267     979.1       49    SwPowerCap   |=====================           |
    1020.851     1267     979.1       49    SwPowerCap   |=====================           |
    1071.044     1282    1027.1       50    SwPowerCap   |=====================           |
    1121.976     1282    1027.1       50    SwPowerCap   |=====================           |
    1172.202     1282    1007.8       50    SwPowerCap   |=====================           |
    1223.111     1282    1007.8       50    SwPowerCap   |=====================           |
    1273.299     1260    1006.0       50    SwPowerCap   |=====================           |
    1324.254     1260    1006.0       50    SwPowerCap   |=====================           |
    1375.274     1260     999.4       50    SwPowerCap   |=====================           |
    1426.164     1260     999.4       50    SwPowerCap   |=====================           |
    1476.326     1260     993.6       50    SwPowerCap   |=====================           |
    1527.192     1260     993.6       50    SwPowerCap   |=====================           |
    1577.265     1260     988.9       50    SwPowerCap   |=====================           |
    1628.182     1260     988.9       50    SwPowerCap   |=====================           |
    1679.178     1260     992.0       50    SwPowerCap   |=====================           |
    1730.102     1260     992.0       50    SwPowerCap   |=====================           |
    1781.028     1260     993.3       50    SwPowerCap   |=====================           |
    1831.971     1260     993.3       50    SwPowerCap   |=====================           |
    1882.835     1267     994.8       50    SwPowerCap   |=====================           |
    1933.906     1267     994.8       50    SwPowerCap   |=====================           |
    1984.726     1260     994.9       50    SwPowerCap   |=====================           |
    2035.716     1260     994.9       50    SwPowerCap   |=====================           |
    2086.543     1267     993.4       51    SwPowerCap   |=====================           |
    2137.494     1267     993.4       51    SwPowerCap   |=====================           |
    2188.460     1267     992.4       50    SwPowerCap   |=====================           |
    2239.432     1267     992.4       50    SwPowerCap   |=====================           |
    2290.519     1260     991.5       50    SwPowerCap   |=====================           |
    2341.519     1260     991.5       50    SwPowerCap   |=====================           |
    2392.523     1275     991.4       51    SwPowerCap   |=====================           |
    2443.453     1275     991.4       51    SwPowerCap   |=====================           |
    2494.518     1275     992.6       51    SwPowerCap   |=====================           |
    2545.443     1275     992.6       51    SwPowerCap   |=====================           |
    2596.495     1267     993.0       51    SwPowerCap   |=====================           |
    2647.396     1260     993.0       51    SwPowerCap   |=====================           |
    2698.392     1260     994.4       51    SwPowerCap   |=====================           |
    2749.363     1260     994.5       51    SwPowerCap   |=====================           |
    2800.441     1260     994.5       51    SwPowerCap   |=====================           |
    2851.498     1260     994.3       51    SwPowerCap   |=====================           |
    2902.429     1260     994.3       51    SwPowerCap   |=====================           |
    2953.424     1260     993.7       51    SwPowerCap   |=====================           |
    3003.533     1260     993.7       51    SwPowerCap   |=====================           |
    3054.469     1260     993.7       51    SwPowerCap   |=====================           |
    3105.321     1260     993.7       51    SwPowerCap   |=====================           |
    3156.268     1297     995.0       51    SwPowerCap   |=====================           |
    3207.252     1297     995.0       51    SwPowerCap   |=====================           |
    3258.163     1282     995.3       51    SwPowerCap   |=====================           |
    3309.097     1282     995.3       51    SwPowerCap   |=====================           |
    3359.970     1260     995.4       51    SwPowerCap   |=====================           |
    3410.989     1260     995.4       51    SwPowerCap   |=====================           |
    3461.943     1260     994.5       51    SwPowerCap   |=====================           |
    3512.988     1260     994.5       51    SwPowerCap   |=====================           |
    3564.109     1260     993.6       51    SwPowerCap   |=====================           |
    3615.022     1260     993.6       51    SwPowerCap   |=====================           |
    3666.118     1282     992.0       51    SwPowerCap   |=====================           |
    3716.996     1282     992.0       51    SwPowerCap   |=====================           |
    3768.073     1275     993.3       51    SwPowerCap   |=====================           |
    3818.940     1275     993.3       51    SwPowerCap   |=====================           |
    3869.022     1267     994.0       51    SwPowerCap   |=====================           |
    3919.993     1267     994.0       51    SwPowerCap   |=====================           |
    3971.091     1267     993.8       51    SwPowerCap   |=====================           |
    4021.389     1267     993.8       51    SwPowerCap   |=====================           |
    4071.511     1260     993.7       52    SwPowerCap   |=====================           |
    4122.238     1260     993.7       52    SwPowerCap   |=====================           |
    4173.351     1260     992.7       52    SwPowerCap   |=====================           |
    4224.202     1260     992.7       52    SwPowerCap   |=====================           |
    4274.375     1260     992.5       52    SwPowerCap   |=====================           |
    4325.247     1260     992.5       52    SwPowerCap   |=====================           |
    4375.395     1260     991.8       52    SwPowerCap   |=====================           |
    4426.285     1260     991.8       52    SwPowerCap   |=====================           |
    4476.521     1297     993.5       52    SwPowerCap   |=====================           |
    4527.365     1297     993.5       52    SwPowerCap   |=====================           |
    4577.592     1260     994.4       52    SwPowerCap   |=====================           |
    4628.500     1260     994.4       52    SwPowerCap   |=====================           |
    4678.661     1260     994.4       52    SwPowerCap   |=====================           |
    4729.553     1260     994.4       52    SwPowerCap   |=====================           |
    4779.684     1267     993.1       52    SwPowerCap   |=====================           |
    4830.499     1267     993.1       52    SwPowerCap   |=====================           |
    4880.619     1267     993.3       52    SwPowerCap   |=====================           |
    4931.344     1267     993.3       52    SwPowerCap   |=====================           |
    4982.473     1267     992.8       52    SwPowerCap   |=====================           |
    5032.557     1267     992.8       52    SwPowerCap   |=====================           |
    5082.652     1260     992.5       52    SwPowerCap   |=====================           |
Average Runtime: 6156.31 us
Average Throughput: 1428.79 TFLOP/s
```

</details>

### 32768x32768x32768

<details>
<summary>10 runs</summary>

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 4187.500 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4165 J (avg 994.7 W over window)
SM Clock: avg 1193.8 MHz sd 133.7 MHz min 1102 MHz max 1965 MHz
Power: avg 897.0 W min 238.411 W max 1013.2 W
Temp: avg 43.9 C min 27 C max 47 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.249     1965     238.4       27          none   |================================|
      58.947     1965     238.4       27          none   |================================|
     109.838     1425     282.0       36          none   |=======================         |
     160.722     1425     282.0       36          none   |=======================         |
     211.666     1162     364.1       37    SwPowerCap   |===================             |
     262.580     1170     364.1       37    SwPowerCap   |===================             |
     313.387     1170     458.2       39    SwPowerCap   |===================             |
     364.210     1252     458.2       39    SwPowerCap   |====================            |
     414.920     1252     527.1       41    SwPowerCap   |====================            |
     465.751     1185     608.3       42    SwPowerCap   |===================             |
     516.637     1185     608.3       42    SwPowerCap   |===================             |
     567.518     1117     694.1       42    SwPowerCap   |==================              |
     618.454     1117     694.1       42    SwPowerCap   |==================              |
     669.334     1185     769.9       43    SwPowerCap   |===================             |
     720.338     1185     769.9       43    SwPowerCap   |===================             |
     771.258     1215     828.9       43    SwPowerCap   |====================            |
     822.255     1215     828.9       43    SwPowerCap   |====================            |
     873.170     1162     920.2       43    SwPowerCap   |===================             |
     924.133     1162     920.2       43    SwPowerCap   |===================             |
     975.119     1110     994.8       44    SwPowerCap   |==================              |
    1026.092     1110     994.8       44    SwPowerCap   |==================              |
    1077.020     1222    1013.2       44    SwPowerCap   |====================            |
    1127.992     1222    1013.2       44    SwPowerCap   |====================            |
    1179.009     1192    1003.4       44    SwPowerCap   |===================             |
    1229.963     1192    1003.4       44    SwPowerCap   |===================             |
    1280.853     1147     999.2       44    SwPowerCap   |===================             |
    1331.711     1147     999.2       44    SwPowerCap   |===================             |
    1382.603     1162     991.8       44    SwPowerCap   |===================             |
    1433.390     1162     991.8       44    SwPowerCap   |===================             |
    1485.217     1192     987.8       45    SwPowerCap   |===================             |
    1536.139     1192     987.8       45    SwPowerCap   |===================             |
    1587.027     1192     992.0       45    SwPowerCap   |===================             |
    1637.980     1192     992.0       45    SwPowerCap   |===================             |
    1689.055     1125     990.0       44    SwPowerCap   |==================              |
    1740.053     1125     990.0       44    SwPowerCap   |==================              |
    1790.986     1102     991.0       45    SwPowerCap   |==================              |
    1841.942     1102     991.0       45    SwPowerCap   |==================              |
    1892.861     1117     990.0       45    SwPowerCap   |==================              |
    1943.864     1117     990.0       45    SwPowerCap   |==================              |
    1994.791     1102     990.3       45    SwPowerCap   |==================              |
    2047.719     1102     990.3       45    SwPowerCap   |==================              |
    2098.684     1162     991.0       45    SwPowerCap   |===================             |
    2149.597     1162     991.0       45    SwPowerCap   |===================             |
    2200.508     1215     995.1       45    SwPowerCap   |====================            |
    2251.446     1215     995.1       45    SwPowerCap   |====================            |
    2305.426     1215     995.1       45    SwPowerCap   |====================            |
    2356.181     1215     995.1       45    SwPowerCap   |====================            |
    2406.957     1110     995.9       45    SwPowerCap   |==================              |
    2457.685     1110     995.9       45    SwPowerCap   |==================              |
    2508.334     1200     997.4       46    SwPowerCap   |====================            |
    2559.087     1200     997.4       46    SwPowerCap   |====================            |
    2609.840     1117     996.7       46    SwPowerCap   |==================              |
    2660.573     1117     996.7       46    SwPowerCap   |==================              |
    2711.454     1125     996.4       46    SwPowerCap   |==================              |
    2762.248     1125     996.4       46    SwPowerCap   |==================              |
    2813.062     1200     998.4       46    SwPowerCap   |====================            |
    2863.896     1200     998.4       46    SwPowerCap   |====================            |
    2914.716     1170     998.1       46    SwPowerCap   |===================             |
    2965.552     1147     998.1       46    SwPowerCap   |===================             |
    3016.364     1147     998.9       46    SwPowerCap   |===================             |
    3067.136     1185     998.9       46    SwPowerCap   |===================             |
    3117.892     1185     998.7       46    SwPowerCap   |===================             |
    3168.704     1117     997.8       46    SwPowerCap   |==================              |
    3219.529     1117     997.8       46    SwPowerCap   |==================              |
    3270.334     1170     998.8       46    SwPowerCap   |===================             |
    3321.128     1170     998.8       46    SwPowerCap   |===================             |
    3371.903     1155     995.0       46    SwPowerCap   |===================             |
    3422.665     1155     995.0       46    SwPowerCap   |===================             |
    3474.337     1222     995.5       46    SwPowerCap   |====================            |
    3525.046     1222     995.5       46    SwPowerCap   |====================            |
    3575.912     1207     991.5       46    SwPowerCap   |====================            |
    3626.637     1207     991.5       46    SwPowerCap   |====================            |
    3677.707     1140     992.8       46    SwPowerCap   |===================             |
    3728.471     1140     992.8       46    SwPowerCap   |===================             |
    3779.516     1192     992.0       46    SwPowerCap   |===================             |
    3830.249     1192     992.0       46    SwPowerCap   |===================             |
    3881.333     1185     993.6       46    SwPowerCap   |===================             |
    3932.040     1185     993.6       46    SwPowerCap   |===================             |
    3983.019     1200     994.1       47    SwPowerCap   |====================            |
    4034.843     1200     994.1       47    SwPowerCap   |====================            |
    4085.882     1177     992.9       46    SwPowerCap   |===================             |
    4136.661     1177     992.9       46    SwPowerCap   |===================             |
Average Runtime: 50301.8 us
Average Throughput: 1398.93 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 4338.983 ms (84 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4325 J (avg 996.9 W over window)
SM Clock: avg 1189.8 MHz sd 154.5 MHz min 1065 MHz max 1965 MHz
Power: avg 899.4 W min 255.52 W max 1021.66 W
Temp: avg 61.8 C min 47 C max 64 C
Throttle: SwPowerCap

Trace (84 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.280     1965     255.5       47          none   |================================|
      51.510     1965     270.0       47          none   |================================|
     102.281     1965     270.0       47          none   |================================|
     153.051     1237     339.3       55    SwPowerCap   |====================            |
     203.940     1237     339.3       55    SwPowerCap   |====================            |
     254.731     1237     436.2       57    SwPowerCap   |====================            |
     307.638     1237     436.2       57    SwPowerCap   |====================            |
     358.580     1245     497.8       58    SwPowerCap   |====================            |
     409.473     1245     497.8       58    SwPowerCap   |====================            |
     460.508     1192     592.7       60    SwPowerCap   |===================             |
     511.348     1192     592.7       60    SwPowerCap   |===================             |
     562.228     1260     655.6       60    SwPowerCap   |=====================           |
     613.118     1260     655.6       60    SwPowerCap   |=====================           |
     663.994     1065     739.9       60    SwPowerCap   |=================               |
     714.847     1215     739.9       60    SwPowerCap   |====================            |
     768.821     1215     801.7       61    SwPowerCap   |====================            |
     819.624     1117     888.6       61    SwPowerCap   |==================              |
     870.436     1117     888.6       61    SwPowerCap   |==================              |
     921.184     1162     948.6       61    SwPowerCap   |===================             |
     971.981     1162     948.6       61    SwPowerCap   |===================             |
    1022.707     1162    1021.7       62    SwPowerCap   |===================             |
    1073.521     1162    1021.7       62    SwPowerCap   |===================             |
    1126.281     1177    1012.9       62    SwPowerCap   |===================             |
    1179.039     1177    1012.9       62    SwPowerCap   |===================             |
    1240.105     1102    1008.7       62    SwPowerCap   |==================              |
    1290.981     1102    1008.7       62    SwPowerCap   |==================              |
    1347.917     1170    1003.5       62    SwPowerCap   |===================             |
    1401.790     1170    1003.5       62    SwPowerCap   |===================             |
    1453.765     1102     997.3       62    SwPowerCap   |==================              |
    1504.614     1102     997.3       62    SwPowerCap   |==================              |
    1556.492     1147     991.9       62    SwPowerCap   |===================             |
    1607.364     1147     991.9       62    SwPowerCap   |===================             |
    1658.245     1162     997.1       62    SwPowerCap   |===================             |
    1709.128     1162     997.1       62    SwPowerCap   |===================             |
    1759.983     1162     993.4       62    SwPowerCap   |===================             |
    1810.865     1162     993.4       62    SwPowerCap   |===================             |
    1861.763     1125     994.4       62    SwPowerCap   |==================              |
    1912.558     1125     994.4       62    SwPowerCap   |==================              |
    1963.412     1162     993.6       63    SwPowerCap   |===================             |
    2017.169     1140     993.6       63    SwPowerCap   |===================             |
    2067.891     1140     994.7       63    SwPowerCap   |===================             |
    2118.663     1215     994.7       63    SwPowerCap   |====================            |
    2169.418     1215     992.6       63    SwPowerCap   |====================            |
    2220.230     1170     993.1       63    SwPowerCap   |===================             |
    2270.983     1170     993.1       63    SwPowerCap   |===================             |
    2321.812     1110     994.5       63    SwPowerCap   |==================              |
    2372.617     1110     994.5       63    SwPowerCap   |==================              |
    2423.439     1132     993.8       63    SwPowerCap   |==================              |
    2474.383     1132     993.8       63    SwPowerCap   |==================              |
    2525.307     1155     994.7       63    SwPowerCap   |===================             |
    2576.053     1155     994.7       63    SwPowerCap   |===================             |
    2626.925     1177     993.7       63    SwPowerCap   |===================             |
    2677.727     1177     993.7       63    SwPowerCap   |===================             |
    2728.588     1222     993.3       64    SwPowerCap   |====================            |
    2779.455     1222     993.3       64    SwPowerCap   |====================            |
    2837.352     1110     996.2       64    SwPowerCap   |==================              |
    2896.441     1110     996.2       64    SwPowerCap   |==================              |
    2947.316     1162     995.5       63    SwPowerCap   |===================             |
    2997.994     1162     995.5       63    SwPowerCap   |===================             |
    3049.803     1140     996.2       64    SwPowerCap   |===================             |
    3100.603     1140     996.2       64    SwPowerCap   |===================             |
    3151.382     1177     995.1       63    SwPowerCap   |===================             |
    3210.350     1177     995.1       63    SwPowerCap   |===================             |
    3267.170     1170     994.8       64    SwPowerCap   |===================             |
    3321.104     1140     993.8       64    SwPowerCap   |===================             |
    3371.984     1140     993.8       64    SwPowerCap   |===================             |
    3422.892     1147     994.8       64    SwPowerCap   |===================             |
    3474.757     1147     994.8       64    SwPowerCap   |===================             |
    3525.598     1170     993.8       64    SwPowerCap   |===================             |
    3576.471     1170     993.8       64    SwPowerCap   |===================             |
    3627.344     1147     994.5       64    SwPowerCap   |===================             |
    3678.239     1147     994.5       64    SwPowerCap   |===================             |
    3729.140     1147     994.6       64    SwPowerCap   |===================             |
    3779.985     1147     994.6       64    SwPowerCap   |===================             |
    3830.847     1110     991.9       64    SwPowerCap   |==================              |
    3881.738     1110     991.9       64    SwPowerCap   |==================              |
    3932.554     1162     992.0       64    SwPowerCap   |===================             |
    3983.430     1162     992.0       64    SwPowerCap   |===================             |
    4034.179     1155     990.4       64    SwPowerCap   |===================             |
    4084.995     1155     990.4       64    SwPowerCap   |===================             |
    4135.805     1155     992.6       64    SwPowerCap   |===================             |
    4186.567     1155     992.6       64    SwPowerCap   |===================             |
    4237.422     1110     992.3       64    SwPowerCap   |==================              |
    4288.221     1110     992.3       64    SwPowerCap   |==================              |
Average Runtime: 52097.3 us
Average Throughput: 1350.72 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 4137.203 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4072 J (avg 984.3 W over window)
SM Clock: avg 1304.6 MHz sd 135.3 MHz min 1170 MHz max 1965 MHz
Power: avg 896.1 W min 251.823 W max 1006.56 W
Temp: avg 51.8 C min 36 C max 54 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.374     1965     251.8       36          none   |================================|
      53.361     1965     251.8       36          none   |================================|
     103.784     1785     303.8       43    SwPowerCap   |=============================   |
     154.449     1785     303.8       43    SwPowerCap   |=============================   |
     205.439     1297     402.9       45    SwPowerCap   |=====================           |
     256.838     1297     402.9       45    SwPowerCap   |=====================           |
     307.915     1342     479.5       47    SwPowerCap   |======================          |
     358.646     1342     479.5       47    SwPowerCap   |======================          |
     409.540     1342     558.3       48    SwPowerCap   |======================          |
     460.280     1342     558.3       48    SwPowerCap   |======================          |
     510.696     1267     634.6       49    SwPowerCap   |=====================           |
     561.984     1267     634.6       49    SwPowerCap   |=====================           |
     625.823     1215     704.2       49    SwPowerCap   |====================            |
     676.096     1215     704.2       49    SwPowerCap   |====================            |
     727.011     1230     762.3       50    SwPowerCap   |====================            |
     780.813     1170     833.1       50    SwPowerCap   |===================             |
     830.970     1170     833.1       50    SwPowerCap   |===================             |
     881.902     1297     907.1       51    SwPowerCap   |=====================           |
     932.545     1297     907.1       51    SwPowerCap   |=====================           |
     983.408     1305     997.3       51    SwPowerCap   |=====================           |
    1034.068     1305     997.3       51    SwPowerCap   |=====================           |
    1084.790     1297    1006.6       52    SwPowerCap   |=====================           |
    1135.590     1297    1006.6       52    SwPowerCap   |=====================           |
    1185.670     1290    1001.9       52    SwPowerCap   |=====================           |
    1235.893     1290    1001.9       52    SwPowerCap   |=====================           |
    1286.243     1275     995.7       52    SwPowerCap   |=====================           |
    1336.923     1275     995.7       52    SwPowerCap   |=====================           |
    1387.808     1267     990.4       52    SwPowerCap   |=====================           |
    1438.566     1267     990.4       52    SwPowerCap   |=====================           |
    1488.956     1237     985.0       52    SwPowerCap   |====================            |
    1539.740     1237     985.0       52    SwPowerCap   |====================            |
    1590.676     1267     988.8       53    SwPowerCap   |=====================           |
    1641.788     1267     988.8       53    SwPowerCap   |=====================           |
    1692.880     1275     991.3       53    SwPowerCap   |=====================           |
    1744.995     1275     991.3       53    SwPowerCap   |=====================           |
    1795.449     1290     995.1       53    SwPowerCap   |=====================           |
    1845.588     1290     995.1       53    SwPowerCap   |=====================           |
    1896.111     1312     998.5       53    SwPowerCap   |=====================           |
    1946.779     1312     998.5       53    SwPowerCap   |=====================           |
    1997.796     1267     996.5       53    SwPowerCap   |=====================           |
    2048.552     1267     996.5       53    SwPowerCap   |=====================           |
    2099.372     1297     995.6       53    SwPowerCap   |=====================           |
    2149.939     1297     995.6       53    SwPowerCap   |=====================           |
    2200.887     1297     993.8       53    SwPowerCap   |=====================           |
    2251.300     1297     993.8       53    SwPowerCap   |=====================           |
    2301.748     1297     995.1       53    SwPowerCap   |=====================           |
    2352.197     1297     995.1       53    SwPowerCap   |=====================           |
    2403.041     1275     995.9       54    SwPowerCap   |=====================           |
    2453.352     1275     995.9       54    SwPowerCap   |=====================           |
    2503.608     1275     997.1       54    SwPowerCap   |=====================           |
    2559.195     1275     997.1       54    SwPowerCap   |=====================           |
    2609.285     1282     996.9       54    SwPowerCap   |=====================           |
    2659.436     1282     996.9       54    SwPowerCap   |=====================           |
    2719.011     1237     996.3       54    SwPowerCap   |====================            |
    2769.866     1237     996.3       54    SwPowerCap   |====================            |
    2821.028     1237     995.1       54    SwPowerCap   |====================            |
    2871.456     1237     995.1       54    SwPowerCap   |====================            |
    2922.087     1297     992.4       54    SwPowerCap   |=====================           |
    2972.341     1297     992.4       54    SwPowerCap   |=====================           |
    3022.919     1275     992.1       54    SwPowerCap   |=====================           |
    3073.392     1275     992.1       54    SwPowerCap   |=====================           |
    3124.365     1305     994.1       54    SwPowerCap   |=====================           |
    3174.833     1305     994.1       54    SwPowerCap   |=====================           |
    3225.618     1275     994.7       54    SwPowerCap   |=====================           |
    3276.284     1275     994.7       54    SwPowerCap   |=====================           |
    3327.098     1282     995.1       54    SwPowerCap   |=====================           |
    3377.895     1282     995.1       54    SwPowerCap   |=====================           |
    3428.337     1275     994.6       54    SwPowerCap   |=====================           |
    3478.867     1275     994.6       54    SwPowerCap   |=====================           |
    3529.237     1260     993.6       54    SwPowerCap   |=====================           |
    3580.125     1260     993.6       54    SwPowerCap   |=====================           |
    3630.408     1260     992.8       54    SwPowerCap   |=====================           |
    3680.946     1282     992.8       54    SwPowerCap   |=====================           |
    3731.357     1282     993.3       54    SwPowerCap   |=====================           |
    3781.857     1230     993.3       54    SwPowerCap   |====================            |
    3832.192     1230     993.6       54    SwPowerCap   |====================            |
    3882.841     1282     993.9       54    SwPowerCap   |=====================           |
    3933.232     1282     993.9       54    SwPowerCap   |=====================           |
    3985.618     1230     993.5       54    SwPowerCap   |====================            |
    4035.761     1230     993.5       54    SwPowerCap   |====================            |
    4086.379     1282     992.8       54    SwPowerCap   |=====================           |
Average Runtime: 49982.7 us
Average Throughput: 1407.86 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 4349.808 ms (85 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4332 J (avg 996.0 W over window)
SM Clock: avg 1181.8 MHz sd 154.6 MHz min 1080 MHz max 1965 MHz
Power: avg 898.2 W min 250.256 W max 1020.82 W
Temp: avg 51.2 C min 36 C max 54 C
Throttle: SwPowerCap

Trace (85 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.257     1965     250.3       36          none   |================================|
      51.847     1965     267.8       36          none   |================================|
     102.721     1965     267.8       36          none   |================================|
     153.531     1147     362.7       47          none   |===================             |
     204.390     1147     362.7       47          none   |===================             |
     255.277     1170     437.0       47    SwPowerCap   |===================             |
     306.115     1170     437.0       47    SwPowerCap   |===================             |
     356.994     1245     519.7       48    SwPowerCap   |====================            |
     407.834     1245     519.7       48    SwPowerCap   |====================            |
     458.712     1282     596.3       49    SwPowerCap   |=====================           |
     509.551     1282     596.3       49    SwPowerCap   |=====================           |
     560.458     1170     669.6       49    SwPowerCap   |===================             |
     611.318     1170     669.6       49    SwPowerCap   |===================             |
     662.198     1170     740.4       49    SwPowerCap   |===================             |
     712.968     1170     740.4       49    SwPowerCap   |===================             |
     763.834     1200     802.9       50    SwPowerCap   |====================            |
     814.609     1200     802.9       50    SwPowerCap   |====================            |
     865.442     1080     888.6       50    SwPowerCap   |==================              |
     916.196     1080     888.6       50    SwPowerCap   |==================              |
     967.013     1162     963.0       51    SwPowerCap   |===================             |
    1017.844     1162     963.0       51    SwPowerCap   |===================             |
    1068.598     1177    1020.8       51    SwPowerCap   |===================             |
    1120.473     1177    1020.8       51    SwPowerCap   |===================             |
    1171.203     1125    1001.3       51    SwPowerCap   |==================              |
    1222.001     1125    1001.3       51    SwPowerCap   |==================              |
    1272.773     1170    1003.1       52    SwPowerCap   |===================             |
    1323.596     1170    1003.1       52    SwPowerCap   |===================             |
    1374.406     1155     997.3       51    SwPowerCap   |===================             |
    1425.205     1155     997.3       51    SwPowerCap   |===================             |
    1476.001     1155     993.9       51    SwPowerCap   |===================             |
    1526.826     1155     993.9       51    SwPowerCap   |===================             |
    1579.801     1200     990.3       51    SwPowerCap   |====================            |
    1630.712     1200     990.3       51    SwPowerCap   |====================            |
    1681.610     1200     992.8       52    SwPowerCap   |====================            |
    1732.445     1200     992.8       52    SwPowerCap   |====================            |
    1783.260     1155     994.0       52    SwPowerCap   |===================             |
    1834.077     1140     994.0       52    SwPowerCap   |===================             |
    1888.825     1140     993.4       52    SwPowerCap   |===================             |
    1939.768     1155     992.8       52    SwPowerCap   |===================             |
    1990.535     1155     992.8       52    SwPowerCap   |===================             |
    2041.481     1117     992.4       52    SwPowerCap   |==================              |
    2092.256     1117     992.4       52    SwPowerCap   |==================              |
    2143.206     1110     992.3       52    SwPowerCap   |==================              |
    2193.970     1110     992.3       52    SwPowerCap   |==================              |
    2244.855     1110     990.4       52    SwPowerCap   |==================              |
    2295.704     1110     990.4       52    SwPowerCap   |==================              |
    2346.619     1200     992.8       53    SwPowerCap   |====================            |
    2397.519     1200     992.8       53    SwPowerCap   |====================            |
    2448.420     1117     994.1       52    SwPowerCap   |==================              |
    2499.328     1117     994.1       52    SwPowerCap   |==================              |
    2550.386     1110     996.2       53    SwPowerCap   |==================              |
    2601.292     1110     996.2       53    SwPowerCap   |==================              |
    2652.196     1140     993.4       53    SwPowerCap   |===================             |
    2703.065     1140     993.4       53    SwPowerCap   |===================             |
    2753.972     1140     992.7       53    SwPowerCap   |===================             |
    2804.703     1140     992.7       53    SwPowerCap   |===================             |
    2856.575     1177     992.6       53    SwPowerCap   |===================             |
    2907.398     1177     992.6       53    SwPowerCap   |===================             |
    2958.275     1170     993.0       53    SwPowerCap   |===================             |
    3009.173     1170     993.0       53    SwPowerCap   |===================             |
    3065.104     1102     992.4       53    SwPowerCap   |==================              |
    3116.934     1102     992.4       53    SwPowerCap   |==================              |
    3167.752     1132     991.1       53    SwPowerCap   |==================              |
    3218.672     1132     991.1       53    SwPowerCap   |==================              |
    3269.597     1102     991.6       53    SwPowerCap   |==================              |
    3320.503     1102     991.6       53    SwPowerCap   |==================              |
    3371.433     1155     988.1       53    SwPowerCap   |===================             |
    3422.323     1155     988.1       53    SwPowerCap   |===================             |
    3473.261     1140     991.0       54    SwPowerCap   |===================             |
    3524.160     1140     991.0       54    SwPowerCap   |===================             |
    3575.249     1155     990.5       53    SwPowerCap   |===================             |
    3626.137     1155     990.5       53    SwPowerCap   |===================             |
    3677.067     1170     991.1       53    SwPowerCap   |===================             |
    3727.902     1170     991.1       53    SwPowerCap   |===================             |
    3778.791     1147     991.4       53    SwPowerCap   |===================             |
    3830.657     1147     991.4       53    SwPowerCap   |===================             |
    3882.551     1147     990.7       53    SwPowerCap   |===================             |
    3933.565     1147     990.7       53    SwPowerCap   |===================             |
    3992.603     1140     990.3       54    SwPowerCap   |===================             |
    4043.549     1177     991.2       54    SwPowerCap   |===================             |
    4094.342     1177     991.2       54    SwPowerCap   |===================             |
    4145.268     1110     992.9       54    SwPowerCap   |==================              |
    4196.118     1110     992.9       54    SwPowerCap   |==================              |
    4248.114     1102     991.9       54    SwPowerCap   |==================              |
    4299.015     1102     991.9       54    SwPowerCap   |==================              |
Average Runtime: 52436.6 us
Average Throughput: 1341.98 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 4327.371 ms (84 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4237 J (avg 979.2 W over window)
SM Clock: avg 1160.7 MHz sd 164.8 MHz min 982 MHz max 1965 MHz
Power: avg 902.7 W min 253.436 W max 1012.43 W
Temp: avg 46.1 C min 31 C max 49 C
Throttle: SwPowerCap

Trace (84 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.204     1965     253.4       31          none   |================================|
      72.354     1965     311.9       31          none   |================================|
     123.219     1965     311.9       31          none   |================================|
     173.965      982     393.5       40    SwPowerCap   |================                |
     224.934      982     393.5       40    SwPowerCap   |================                |
     275.674     1267     471.0       42    SwPowerCap   |=====================           |
     326.652     1267     471.0       42    SwPowerCap   |=====================           |
     377.423     1222     547.1       43    SwPowerCap   |====================            |
     428.374     1222     547.1       43    SwPowerCap   |====================            |
     479.313     1215     627.5       44    SwPowerCap   |====================            |
     530.302     1215     627.5       44    SwPowerCap   |====================            |
     581.092     1012     692.9       44    SwPowerCap   |================                |
     632.164     1012     692.9       44    SwPowerCap   |================                |
     682.937     1207     768.6       45    SwPowerCap   |====================            |
     733.954     1207     768.6       45    SwPowerCap   |====================            |
     784.744     1117     840.0       45    SwPowerCap   |==================              |
     835.812     1117     840.0       45    SwPowerCap   |==================              |
     886.580     1170     917.4       46    SwPowerCap   |===================             |
     937.639     1170     917.4       46    SwPowerCap   |===================             |
     988.404     1140     990.6       46    SwPowerCap   |===================             |
    1039.419     1140     990.6       46    SwPowerCap   |===================             |
    1090.189     1102    1012.4       46    SwPowerCap   |==================              |
    1141.083     1102    1012.4       46    SwPowerCap   |==================              |
    1191.790     1155    1001.0       46    SwPowerCap   |===================             |
    1242.631     1155    1001.0       46    SwPowerCap   |===================             |
    1293.402     1140     999.2       46    SwPowerCap   |===================             |
    1344.289     1140     999.2       46    SwPowerCap   |===================             |
    1395.988     1065     994.4       46    SwPowerCap   |=================               |
    1446.882     1065     994.4       46    SwPowerCap   |=================               |
    1497.635     1155     991.2       47    SwPowerCap   |===================             |
    1548.547     1155     991.2       47    SwPowerCap   |===================             |
    1599.331     1155    1003.8       47    SwPowerCap   |===================             |
    1650.240     1155    1003.8       47    SwPowerCap   |===================             |
    1701.104     1147     999.5       46    SwPowerCap   |===================             |
    1752.010     1147     999.5       46    SwPowerCap   |===================             |
    1802.923     1155     998.8       47    SwPowerCap   |===================             |
    1853.851     1155     998.8       47    SwPowerCap   |===================             |
    1904.744     1155     996.1       47    SwPowerCap   |===================             |
    1955.666     1155     996.1       47    SwPowerCap   |===================             |
    2006.478     1170     995.1       47    SwPowerCap   |===================             |
    2061.404     1170     995.1       47    SwPowerCap   |===================             |
    2116.265     1140     995.0       47    SwPowerCap   |===================             |
    2167.166     1140     995.0       47    SwPowerCap   |===================             |
    2229.160     1162     995.5       47    SwPowerCap   |===================             |
    2282.068     1132     996.8       47    SwPowerCap   |==================              |
    2333.019     1132     996.8       47    SwPowerCap   |==================              |
    2383.861     1132     994.7       47    SwPowerCap   |==================              |
    2434.929     1132     994.7       47    SwPowerCap   |==================              |
    2485.717     1087     992.6       47    SwPowerCap   |==================              |
    2536.650     1087     992.6       47    SwPowerCap   |==================              |
    2587.486     1110     987.6       48    SwPowerCap   |==================              |
    2638.426     1110     987.6       48    SwPowerCap   |==================              |
    2689.304     1117     986.7       48    SwPowerCap   |==================              |
    2740.228     1117     986.7       48    SwPowerCap   |==================              |
    2791.053     1185     987.5       48    SwPowerCap   |===================             |
    2841.955     1185     987.5       48    SwPowerCap   |===================             |
    2896.618     1170     992.1       49    SwPowerCap   |===================             |
    2947.491     1170     992.1       49    SwPowerCap   |===================             |
    2998.166     1035     984.0       47    SwPowerCap   |=================               |
    3049.050     1035     984.0       47    SwPowerCap   |=================               |
    3099.658     1192     983.9       48    SwPowerCap   |===================             |
    3150.423     1192     983.9       48    SwPowerCap   |===================             |
    3201.055     1050     984.0       48    SwPowerCap   |=================               |
    3251.894     1050     984.0       48    SwPowerCap   |=================               |
    3302.535     1147     982.1       48    SwPowerCap   |===================             |
    3353.361     1147     982.1       48    SwPowerCap   |===================             |
    3404.042     1155     984.1       48    SwPowerCap   |===================             |
    3454.971     1155     984.1       48    SwPowerCap   |===================             |
    3505.615     1117     982.6       48    SwPowerCap   |==================              |
    3556.514     1117     982.6       48    SwPowerCap   |==================              |
    3607.167     1117     983.1       48    SwPowerCap   |==================              |
    3658.090     1117     983.1       48    SwPowerCap   |==================              |
    3708.714     1035     987.5       48    SwPowerCap   |=================               |
    3759.634     1035     987.5       48    SwPowerCap   |=================               |
    3810.255     1065     986.5       48    SwPowerCap   |=================               |
    3861.169     1065     986.5       48    SwPowerCap   |=================               |
    3915.042     1072     983.7       48    SwPowerCap   |=================               |
    3967.971     1072     983.7       48    SwPowerCap   |=================               |
    4018.956     1102     986.4       48    SwPowerCap   |==================              |
    4070.934     1147     986.4       48    SwPowerCap   |===================             |
    4121.731     1147     988.3       48    SwPowerCap   |===================             |
    4172.557     1155     988.3       48    SwPowerCap   |===================             |
    4225.401     1155     988.5       48    SwPowerCap   |===================             |
    4276.298     1155     991.1       49    SwPowerCap   |===================             |
Average Runtime: 52229.6 us
Average Throughput: 1347.3 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 4262.961 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4197 J (avg 984.7 W over window)
SM Clock: avg 1258.9 MHz sd 180.4 MHz min 952 MHz max 1965 MHz
Power: avg 888.9 W min 249.409 W max 998.826 W
Temp: avg 55.1 C min 40 C max 59 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.429     1965     249.4       40          none   |================================|
      51.499     1965     249.4       40          none   |================================|
     101.977     1965     306.1       40          none   |================================|
     152.607     1965     306.1       40          none   |================================|
     203.053     1237     370.5       48    SwPowerCap   |====================            |
     253.761     1237     370.5       48    SwPowerCap   |====================            |
     303.905     1350     461.9       50    SwPowerCap   |======================          |
     354.478     1350     461.9       50    SwPowerCap   |======================          |
     405.031     1170     527.2       52    SwPowerCap   |===================             |
     455.628     1170     527.2       52    SwPowerCap   |===================             |
     505.776     1275     619.2       52    SwPowerCap   |=====================           |
     556.584     1275     619.2       52    SwPowerCap   |=====================           |
     620.154      952     691.6       54    SwPowerCap   |================                |
     671.800      952     738.8       52    SwPowerCap   |================                |
     725.155      952     738.8       52    SwPowerCap   |================                |
     777.443     1327     828.5       53    SwPowerCap   |======================          |
     832.031     1327     828.5       53    SwPowerCap   |======================          |
     883.316     1222     903.9       54    SwPowerCap   |====================            |
     933.975     1222     903.9       54    SwPowerCap   |====================            |
     984.950     1237     977.8       55    SwPowerCap   |====================            |
    1062.094     1170     977.8       55    SwPowerCap   |===================             |
    1113.274     1170     998.8       55    SwPowerCap   |===================             |
    1171.749     1162     994.4       55    SwPowerCap   |===================             |
    1222.962     1162     994.4       55    SwPowerCap   |===================             |
    1274.028     1312     989.7       55    SwPowerCap   |=====================           |
    1325.244     1312     989.7       55    SwPowerCap   |=====================           |
    1376.131     1200     987.1       56    SwPowerCap   |====================            |
    1426.779     1200     987.1       56    SwPowerCap   |====================            |
    1477.507     1162     982.8       56    SwPowerCap   |===================             |
    1528.574     1162     982.8       56    SwPowerCap   |===================             |
    1579.109     1162     978.8       56    SwPowerCap   |===================             |
    1629.648     1162     978.8       56    SwPowerCap   |===================             |
    1680.641     1245     996.7       56    SwPowerCap   |====================            |
    1731.854     1245     996.7       56    SwPowerCap   |====================            |
    1783.542     1282     990.3       56    SwPowerCap   |=====================           |
    1834.000     1282     990.3       56    SwPowerCap   |=====================           |
    1885.486     1327     990.4       56    SwPowerCap   |======================          |
    1935.864     1327     990.4       56    SwPowerCap   |======================          |
    1986.584     1050     991.6       57    SwPowerCap   |=================               |
    2036.947     1050     991.6       57    SwPowerCap   |=================               |
    2087.237     1335     987.4       56    SwPowerCap   |======================          |
    2137.486     1335     987.4       56    SwPowerCap   |======================          |
    2187.673     1027     992.8       58    SwPowerCap   |=================               |
    2238.608     1027     992.8       58    SwPowerCap   |=================               |
    2289.016     1290     983.7       56    SwPowerCap   |=====================           |
    2339.807     1290     983.7       56    SwPowerCap   |=====================           |
    2389.952     1260     980.6       57    SwPowerCap   |=====================           |
    2440.947     1260     980.6       57    SwPowerCap   |=====================           |
    2491.223     1267     981.3       57    SwPowerCap   |=====================           |
    2541.480     1267     981.3       57    SwPowerCap   |=====================           |
    2591.835     1237     981.9       57    SwPowerCap   |====================            |
    2642.176     1237     981.9       57    SwPowerCap   |====================            |
    2692.524     1260     984.3       57    SwPowerCap   |=====================           |
    2742.754     1260     984.3       57    SwPowerCap   |=====================           |
    2793.877     1162     984.4       57    SwPowerCap   |===================             |
    2844.486     1162     984.4       57    SwPowerCap   |===================             |
    2895.629     1237     985.5       58    SwPowerCap   |====================            |
    2945.842     1237     985.5       58    SwPowerCap   |====================            |
    2995.962     1237     980.1       57    SwPowerCap   |====================            |
    3046.550     1237     980.1       57    SwPowerCap   |====================            |
    3096.773     1237     983.1       57    SwPowerCap   |====================            |
    3147.227     1237     983.1       57    SwPowerCap   |====================            |
    3197.472     1162     976.0       57    SwPowerCap   |===================             |
    3247.727     1162     976.0       57    SwPowerCap   |===================             |
    3297.926     1237     984.6       57    SwPowerCap   |====================            |
    3348.483     1237     984.6       57    SwPowerCap   |====================            |
    3398.642     1260     984.3       58    SwPowerCap   |=====================           |
    3449.059     1260     984.3       58    SwPowerCap   |=====================           |
    3500.240     1282     982.6       58    SwPowerCap   |=====================           |
    3550.803     1282     982.6       58    SwPowerCap   |=====================           |
    3603.068     1312     985.3       58    SwPowerCap   |=====================           |
    3653.791     1312     985.3       58    SwPowerCap   |=====================           |
    3704.030     1155     987.5       59    SwPowerCap   |===================             |
    3754.880     1155     987.5       59    SwPowerCap   |===================             |
    3808.159     1275     984.9       58    SwPowerCap   |=====================           |
    3858.728     1275     984.9       58    SwPowerCap   |=====================           |
    3909.137     1222     982.7       58    SwPowerCap   |====================            |
    3959.634     1222     982.7       58    SwPowerCap   |====================            |
    4009.991     1275     983.9       58    SwPowerCap   |=====================           |
    4060.818     1275     983.9       58    SwPowerCap   |=====================           |
    4111.116     1252     986.7       58    SwPowerCap   |====================            |
    4161.664     1260     986.7       58    SwPowerCap   |=====================           |
    4211.815     1260     987.7       58    SwPowerCap   |=====================           |
Average Runtime: 51334.8 us
Average Throughput: 1370.78 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 4378.084 ms (86 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4339 J (avg 991.2 W over window)
SM Clock: avg 1182.4 MHz sd 177.6 MHz min 1035 MHz max 1965 MHz
Power: avg 899.8 W min 245.148 W max 1004.06 W
Temp: avg 51.6 C min 36 C max 54 C
Throttle: SwPowerCap

Trace (86 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.239     1965     245.1       36          none   |================================|
      53.175     1965     245.1       36          none   |================================|
     103.874     1965     315.9       45          none   |================================|
     154.829     1965     315.9       45          none   |================================|
     205.541     1162     398.1       47    SwPowerCap   |===================             |
     256.484     1162     398.1       47    SwPowerCap   |===================             |
     307.148     1177     473.6       48    SwPowerCap   |===================             |
     358.023     1177     473.6       48    SwPowerCap   |===================             |
     408.746     1117     555.4       49    SwPowerCap   |==================              |
     459.603     1117     555.4       49    SwPowerCap   |==================              |
     510.287     1192     628.7       50    SwPowerCap   |===================             |
     561.230     1192     628.7       50    SwPowerCap   |===================             |
     612.047     1035     699.6       50    SwPowerCap   |=================               |
     662.977     1035     699.6       50    SwPowerCap   |=================               |
     713.701     1125     775.4       50    SwPowerCap   |==================              |
     764.526     1125     775.4       50    SwPowerCap   |==================              |
     815.249     1110     848.6       50    SwPowerCap   |==================              |
     866.094     1110     848.6       50    SwPowerCap   |==================              |
     916.873     1117     923.8       51    SwPowerCap   |==================              |
     967.704     1117     923.8       51    SwPowerCap   |==================              |
    1018.575     1125     999.6       51    SwPowerCap   |==================              |
    1069.410     1125     999.6       51    SwPowerCap   |==================              |
    1120.275     1177    1004.1       51    SwPowerCap   |===================             |
    1171.119     1177    1004.1       51    SwPowerCap   |===================             |
    1221.962     1057    1001.3       51    SwPowerCap   |=================               |
    1272.780     1057    1001.3       51    SwPowerCap   |=================               |
    1323.681     1072     998.1       51    SwPowerCap   |=================               |
    1374.414     1072     998.1       51    SwPowerCap   |=================               |
    1425.256     1125     994.2       52    SwPowerCap   |==================              |
    1475.970     1125     994.2       52    SwPowerCap   |==================              |
    1526.843     1117     991.0       52    SwPowerCap   |==================              |
    1577.661     1117     991.0       52    SwPowerCap   |==================              |
    1628.703     1132     994.5       52    SwPowerCap   |==================              |
    1679.533     1132     994.5       52    SwPowerCap   |==================              |
    1730.358     1132     995.1       52    SwPowerCap   |==================              |
    1781.151     1125     995.1       52    SwPowerCap   |==================              |
    1831.912     1125     995.1       52    SwPowerCap   |==================              |
    1882.747     1162     995.1       52    SwPowerCap   |===================             |
    1933.515     1162     995.0       52    SwPowerCap   |===================             |
    1984.382     1110     993.7       52    SwPowerCap   |==================              |
    2037.290     1110     993.7       52    SwPowerCap   |==================              |
    2088.087     1080     994.2       52    SwPowerCap   |==================              |
    2139.052     1080     994.2       52    SwPowerCap   |==================              |
    2189.812     1155     992.0       52    SwPowerCap   |===================             |
    2240.864     1155     992.0       52    SwPowerCap   |===================             |
    2291.598     1125     990.9       53    SwPowerCap   |==================              |
    2342.540     1125     990.9       53    SwPowerCap   |==================              |
    2393.298     1117     992.6       53    SwPowerCap   |==================              |
    2444.290     1117     992.6       53    SwPowerCap   |==================              |
    2495.071     1140     992.9       53    SwPowerCap   |===================             |
    2546.117     1140     992.9       53    SwPowerCap   |===================             |
    2596.886     1117     992.3       53    SwPowerCap   |==================              |
    2647.104     1117     992.3       53    SwPowerCap   |==================              |
    2697.863     1140     992.1       53    SwPowerCap   |===================             |
    2748.830     1140     992.1       53    SwPowerCap   |===================             |
    2800.597     1117     992.1       53    SwPowerCap   |==================              |
    2851.537     1117     992.1       53    SwPowerCap   |==================              |
    2902.270     1117     991.5       53    SwPowerCap   |==================              |
    2953.224     1117     991.5       53    SwPowerCap   |==================              |
    3003.962     1140     991.5       53    SwPowerCap   |===================             |
    3055.020     1140     991.5       53    SwPowerCap   |===================             |
    3105.789     1177     992.7       53    SwPowerCap   |===================             |
    3155.833     1177     992.7       53    SwPowerCap   |===================             |
    3206.596     1185     992.2       53    SwPowerCap   |===================             |
    3257.583     1185     992.2       53    SwPowerCap   |===================             |
    3308.337     1177     994.3       53    SwPowerCap   |===================             |
    3360.241     1177     994.3       53    SwPowerCap   |===================             |
    3410.969     1207     994.7       54    SwPowerCap   |====================            |
    3461.966     1207     994.7       54    SwPowerCap   |====================            |
    3512.722     1192     995.2       54    SwPowerCap   |===================             |
    3563.756     1192     995.2       54    SwPowerCap   |===================             |
    3614.636     1192     994.9       54    SwPowerCap   |===================             |
    3664.667     1192     994.9       54    SwPowerCap   |===================             |
    3715.434     1192     995.7       54    SwPowerCap   |===================             |
    3766.424     1192     995.7       54    SwPowerCap   |===================             |
    3817.189     1207     996.4       54    SwPowerCap   |====================            |
    3868.089     1207     996.4       54    SwPowerCap   |====================            |
    3918.867     1192     996.0       54    SwPowerCap   |===================             |
    3969.854     1192     996.0       54    SwPowerCap   |===================             |
    4021.601     1215     996.1       54    SwPowerCap   |====================            |
    4072.630     1215     996.1       54    SwPowerCap   |====================            |
    4123.410     1185     996.2       54    SwPowerCap   |===================             |
    4174.495     1185     996.2       54    SwPowerCap   |===================             |
    4225.223     1162     996.9       54    SwPowerCap   |===================             |
    4276.220     1162     996.9       54    SwPowerCap   |===================             |
    4326.968     1162     995.5       54    SwPowerCap   |===================             |
Average Runtime: 51896.6 us
Average Throughput: 1355.94 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 4174.678 ms (82 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4101 J (avg 982.6 W over window)
SM Clock: avg 1302.5 MHz sd 141.3 MHz min 1042 MHz max 1965 MHz
Power: avg 891.2 W min 255.387 W max 1018.02 W
Temp: avg 51.0 C min 36 C max 53 C
Throttle: SwPowerCap

Trace (82 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.187     1965     255.4       36          none   |================================|
      51.539     1965     274.8       36          none   |================================|
     102.468     1965     274.8       36          none   |================================|
     153.238     1297     361.6       45    SwPowerCap   |=====================           |
     204.175     1297     361.6       45    SwPowerCap   |=====================           |
     254.940     1297     442.1       46    SwPowerCap   |=====================           |
     305.867     1297     442.1       46    SwPowerCap   |=====================           |
     356.797     1327     508.2       48    SwPowerCap   |======================          |
     407.731     1327     508.2       48    SwPowerCap   |======================          |
     458.667     1335     601.0       49    SwPowerCap   |======================          |
     509.565     1335     601.0       49    SwPowerCap   |======================          |
     560.469     1147     670.5       50    SwPowerCap   |===================             |
     612.297     1147     670.5       50    SwPowerCap   |===================             |
     663.365     1290     735.9       49    SwPowerCap   |=====================           |
     714.125     1290     735.9       49    SwPowerCap   |=====================           |
     765.074     1162     809.2       50    SwPowerCap   |===================             |
     816.847     1162     809.2       50    SwPowerCap   |===================             |
     867.736     1320     884.8       50    SwPowerCap   |=====================           |
     918.431     1320     884.8       50    SwPowerCap   |=====================           |
     969.352     1297     956.7       50    SwPowerCap   |=====================           |
    1020.087     1297     956.7       50    SwPowerCap   |=====================           |
    1070.992     1335    1018.0       51    SwPowerCap   |======================          |
    1121.702     1335    1018.0       51    SwPowerCap   |======================          |
    1172.518     1162    1001.4       51    SwPowerCap   |===================             |
    1223.228     1162    1001.4       51    SwPowerCap   |===================             |
    1274.169     1327     994.3       51    SwPowerCap   |======================          |
    1324.851     1327     994.3       51    SwPowerCap   |======================          |
    1375.808     1342     992.3       52    SwPowerCap   |======================          |
    1426.533     1342     992.3       52    SwPowerCap   |======================          |
    1477.528     1042     975.6       51    SwPowerCap   |=================               |
    1528.255     1042     975.6       51    SwPowerCap   |=================               |
    1581.257     1320     980.2       52    SwPowerCap   |=====================           |
    1632.051     1297     980.2       52    SwPowerCap   |=====================           |
    1682.931     1297     986.5       52    SwPowerCap   |=====================           |
    1733.629     1267     987.5       52    SwPowerCap   |=====================           |
    1784.569     1267     987.5       52    SwPowerCap   |=====================           |
    1835.255     1282     983.7       52    SwPowerCap   |=====================           |
    1886.236     1282     983.7       52    SwPowerCap   |=====================           |
    1936.964     1312     985.5       52    SwPowerCap   |=====================           |
    1987.950     1312     985.5       52    SwPowerCap   |=====================           |
    2038.645     1290     978.2       53    SwPowerCap   |=====================           |
    2089.528     1290     978.2       53    SwPowerCap   |=====================           |
    2140.221     1290     982.7       52    SwPowerCap   |=====================           |
    2191.106     1290     982.7       52    SwPowerCap   |=====================           |
    2241.824     1267     987.5       53    SwPowerCap   |=====================           |
    2292.771     1267     987.5       53    SwPowerCap   |=====================           |
    2343.475     1305     980.9       53    SwPowerCap   |=====================           |
    2394.473     1305     980.9       53    SwPowerCap   |=====================           |
    2445.185     1297     993.4       53    SwPowerCap   |=====================           |
    2496.155     1297     993.4       53    SwPowerCap   |=====================           |
    2546.868     1282     993.3       53    SwPowerCap   |=====================           |
    2597.782     1282     993.3       53    SwPowerCap   |=====================           |
    2648.665     1282     990.2       53    SwPowerCap   |=====================           |
    2699.527     1282     990.2       53    SwPowerCap   |=====================           |
    2750.212     1282     988.6       53    SwPowerCap   |=====================           |
    2801.153     1282     988.6       53    SwPowerCap   |=====================           |
    2851.845     1297     993.2       53    SwPowerCap   |=====================           |
    2902.790     1297     993.2       53    SwPowerCap   |=====================           |
    2953.515     1327     992.4       53    SwPowerCap   |======================          |
    3004.472     1327     992.4       53    SwPowerCap   |======================          |
    3055.210     1290     990.1       53    SwPowerCap   |=====================           |
    3106.204     1290     990.1       53    SwPowerCap   |=====================           |
    3156.899     1215     992.4       53    SwPowerCap   |====================            |
    3207.787     1215     992.4       53    SwPowerCap   |====================            |
    3258.500     1267     989.5       52    SwPowerCap   |=====================           |
    3309.439     1267     989.5       52    SwPowerCap   |=====================           |
    3360.125     1305     989.4       53    SwPowerCap   |=====================           |
    3411.050     1305     989.4       53    SwPowerCap   |=====================           |
    3461.742     1312     989.7       53    SwPowerCap   |=====================           |
    3512.756     1312     989.7       53    SwPowerCap   |=====================           |
    3563.464     1297     988.6       53    SwPowerCap   |=====================           |
    3614.407     1297     988.6       53    SwPowerCap   |=====================           |
    3665.216     1215     989.5       53    SwPowerCap   |====================            |
    3716.033     1215     989.5       53    SwPowerCap   |====================            |
    3766.751     1282     986.6       53    SwPowerCap   |=====================           |
    3817.662     1282     986.6       53    SwPowerCap   |=====================           |
    3868.390     1282     984.4       53    SwPowerCap   |=====================           |
    3919.387     1282     984.4       53    SwPowerCap   |=====================           |
    3971.164     1282     986.5       53    SwPowerCap   |=====================           |
    4022.137     1282     986.5       53    SwPowerCap   |=====================           |
    4072.910     1290     987.2       53    SwPowerCap   |=====================           |
    4123.889     1290     987.2       53    SwPowerCap   |=====================           |
Average Runtime: 50198.3 us
Average Throughput: 1401.81 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 4224.377 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4181 J (avg 989.9 W over window)
SM Clock: avg 1183.1 MHz sd 138.3 MHz min 967 MHz max 1965 MHz
Power: avg 902.9 W min 264.232 W max 1028.36 W
Temp: avg 51.7 C min 37 C max 54 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.257     1965     264.2       37          none   |================================|
      52.070     1965     264.2       37          none   |================================|
     102.849     1477     320.6       37          none   |========================        |
     153.682     1477     320.6       37          none   |========================        |
     204.507     1072     413.7       48    SwPowerCap   |=================               |
     255.328     1072     413.7       48    SwPowerCap   |=================               |
     306.162     1245     501.8       48    SwPowerCap   |====================            |
     356.979     1245     501.8       48    SwPowerCap   |====================            |
     407.795     1207     573.9       49    SwPowerCap   |====================            |
     458.613     1207     573.9       49    SwPowerCap   |====================            |
     510.392     1222     655.3       50    SwPowerCap   |====================            |
     561.289     1222     655.3       50    SwPowerCap   |====================            |
     612.154      967     719.8       50    SwPowerCap   |================                |
     662.990      967     719.8       50    SwPowerCap   |================                |
     713.729     1110     786.7       49    SwPowerCap   |==================              |
     764.514     1110     786.7       49    SwPowerCap   |==================              |
     815.328     1110     858.0       50    SwPowerCap   |==================              |
     866.075     1110     858.0       50    SwPowerCap   |==================              |
     916.912     1177     930.3       51    SwPowerCap   |===================             |
     967.691     1177     930.3       51    SwPowerCap   |===================             |
    1018.535     1170    1005.0       52    SwPowerCap   |===================             |
    1069.394     1170    1005.0       52    SwPowerCap   |===================             |
    1120.262     1170    1028.4       52    SwPowerCap   |===================             |
    1171.109     1170    1028.4       52    SwPowerCap   |===================             |
    1221.977     1155    1005.7       52    SwPowerCap   |===================             |
    1272.870     1170    1005.7       52    SwPowerCap   |===================             |
    1323.698     1170     998.7       52    SwPowerCap   |===================             |
    1374.538     1162     998.7       52    SwPowerCap   |===================             |
    1425.410     1162     993.8       52    SwPowerCap   |===================             |
    1476.275     1170     984.8       52    SwPowerCap   |===================             |
    1527.037     1170     984.8       52    SwPowerCap   |===================             |
    1579.111     1177     989.7       53    SwPowerCap   |===================             |
    1629.891     1177     989.7       53    SwPowerCap   |===================             |
    1680.792     1162     997.1       53    SwPowerCap   |===================             |
    1731.630     1162     997.1       53    SwPowerCap   |===================             |
    1782.452     1162    1001.0       53    SwPowerCap   |===================             |
    1833.354     1162    1001.0       53    SwPowerCap   |===================             |
    1884.116     1162    1000.7       53    SwPowerCap   |===================             |
    1934.980     1162    1000.7       53    SwPowerCap   |===================             |
    1985.807     1170     999.2       53    SwPowerCap   |===================             |
    2036.754     1170     999.2       53    SwPowerCap   |===================             |
    2087.631     1162     997.4       53    SwPowerCap   |===================             |
    2138.522     1162     997.4       53    SwPowerCap   |===================             |
    2189.422     1170     997.6       53    SwPowerCap   |===================             |
    2240.359     1170     997.6       53    SwPowerCap   |===================             |
    2291.241     1162     998.0       53    SwPowerCap   |===================             |
    2342.172     1162     998.0       53    SwPowerCap   |===================             |
    2393.094     1162     997.4       53    SwPowerCap   |===================             |
    2443.977     1162     997.4       53    SwPowerCap   |===================             |
    2494.857     1162     997.3       53    SwPowerCap   |===================             |
    2545.737     1162     997.3       53    SwPowerCap   |===================             |
    2596.582     1162     997.3       53    SwPowerCap   |===================             |
    2647.407     1162     997.3       53    SwPowerCap   |===================             |
    2698.160     1155     996.4       53    SwPowerCap   |===================             |
    2749.015     1155     996.4       53    SwPowerCap   |===================             |
    2799.735     1162     996.4       53    SwPowerCap   |===================             |
    2850.645     1162     996.4       53    SwPowerCap   |===================             |
    2901.348     1162     996.5       54    SwPowerCap   |===================             |
    2952.308     1162     996.5       54    SwPowerCap   |===================             |
    3003.085     1162     996.5       54    SwPowerCap   |===================             |
    3054.138     1162     996.5       54    SwPowerCap   |===================             |
    3104.852     1170     996.6       54    SwPowerCap   |===================             |
    3155.930     1170     996.6       54    SwPowerCap   |===================             |
    3206.703     1147     997.0       54    SwPowerCap   |===================             |
    3257.696     1147     997.0       54    SwPowerCap   |===================             |
    3308.447     1162     996.6       54    SwPowerCap   |===================             |
    3359.466     1162     996.6       54    SwPowerCap   |===================             |
    3410.250     1125     997.2       54    SwPowerCap   |==================              |
    3461.135     1125     997.2       54    SwPowerCap   |==================              |
    3511.883     1147     997.0       54    SwPowerCap   |===================             |
    3562.784     1147     997.0       54    SwPowerCap   |===================             |
    3613.687     1155     997.2       54    SwPowerCap   |===================             |
    3664.582     1155     997.2       54    SwPowerCap   |===================             |
    3715.426     1140     997.4       54    SwPowerCap   |===================             |
    3766.299     1140     997.4       54    SwPowerCap   |===================             |
    3817.182     1140     997.6       54    SwPowerCap   |===================             |
    3867.996     1140     997.6       54    SwPowerCap   |===================             |
    3918.921     1155     997.5       54    SwPowerCap   |===================             |
    3969.731     1155     997.5       54    SwPowerCap   |===================             |
    4020.643     1162     997.4       54    SwPowerCap   |===================             |
    4071.552     1162     997.4       54    SwPowerCap   |===================             |
    4122.485     1170     998.3       54    SwPowerCap   |===================             |
    4173.368     1170     998.3       54    SwPowerCap   |===================             |
Average Runtime: 50924.5 us
Average Throughput: 1381.83 TFLOP/s
```

```
Shape: 32768 * 32768 * 32768
Allocated device memory
Initialized device memory
Window: 4127.235 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4114 J (avg 997.0 W over window)
SM Clock: avg 1263.7 MHz sd 163.2 MHz min 1170 MHz max 1965 MHz
Power: avg 888.1 W min 244.588 W max 1004.81 W
Temp: avg 44.9 C min 29 C max 47 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.250     1965     244.6       29          none   |================================|
      51.731     1965     244.6       29          none   |================================|
     102.776     1965     298.4       38          none   |================================|
     153.587     1965     298.4       38          none   |================================|
     204.662     1297     379.1       40    SwPowerCap   |=====================           |
     255.451     1297     379.1       40    SwPowerCap   |=====================           |
     306.514     1335     459.2       42    SwPowerCap   |======================          |
     357.332     1335     459.2       42    SwPowerCap   |======================          |
     408.467     1237     539.3       42    SwPowerCap   |====================            |
     459.263     1237     539.3       42    SwPowerCap   |====================            |
     510.427     1237     613.3       42    SwPowerCap   |====================            |
     561.195     1237     613.3       42    SwPowerCap   |====================            |
     611.254     1170     677.0       43    SwPowerCap   |===================             |
     662.048     1170     677.0       43    SwPowerCap   |===================             |
     713.128     1207     759.7       44    SwPowerCap   |====================            |
     763.924     1207     759.7       44    SwPowerCap   |====================            |
     814.995     1222     833.2       44    SwPowerCap   |====================            |
     865.789     1222     833.2       44    SwPowerCap   |====================            |
     916.753     1192     906.9       44    SwPowerCap   |===================             |
     967.547     1207     906.9       44    SwPowerCap   |====================            |
    1017.630     1207     981.9       44    SwPowerCap   |====================            |
    1068.363     1260     981.9       44    SwPowerCap   |=====================           |
    1119.254     1260    1004.8       45    SwPowerCap   |=====================           |
    1169.993     1245     998.7       45    SwPowerCap   |====================            |
    1220.947     1245     998.7       45    SwPowerCap   |====================            |
    1271.650     1230     994.5       45    SwPowerCap   |====================            |
    1322.690     1230     994.5       45    SwPowerCap   |====================            |
    1373.391     1200     987.9       45    SwPowerCap   |====================            |
    1424.387     1200     987.9       45    SwPowerCap   |====================            |
    1476.186     1252     988.6       46    SwPowerCap   |====================            |
    1527.250     1252     988.6       46    SwPowerCap   |====================            |
    1578.057     1260     989.6       46    SwPowerCap   |=====================           |
    1629.097     1260     989.6       46    SwPowerCap   |=====================           |
    1679.856     1207     991.5       46    SwPowerCap   |====================            |
    1730.808     1207     991.5       46    SwPowerCap   |====================            |
    1781.640     1237     993.5       46    SwPowerCap   |====================            |
    1832.581     1237     993.5       46    SwPowerCap   |====================            |
    1883.415     1222     994.8       46    SwPowerCap   |====================            |
    1934.315     1222     994.8       46    SwPowerCap   |====================            |
    1985.187     1215     994.1       46    SwPowerCap   |====================            |
    2036.186     1215     994.1       46    SwPowerCap   |====================            |
    2087.156     1252     994.2       46    SwPowerCap   |====================            |
    2137.992     1252     994.2       46    SwPowerCap   |====================            |
    2188.982     1207     993.0       46    SwPowerCap   |====================            |
    2239.875     1207     993.0       46    SwPowerCap   |====================            |
    2290.813     1252     993.1       46    SwPowerCap   |====================            |
    2341.775     1252     993.1       46    SwPowerCap   |====================            |
    2393.745     1207     992.6       46    SwPowerCap   |====================            |
    2444.706     1207     992.6       46    SwPowerCap   |====================            |
    2495.647     1237     992.0       46    SwPowerCap   |====================            |
    2546.623     1237     992.0       46    SwPowerCap   |====================            |
    2597.645     1252     993.3       46    SwPowerCap   |====================            |
    2648.582     1252     993.3       46    SwPowerCap   |====================            |
    2699.552     1222     993.8       46    SwPowerCap   |====================            |
    2750.446     1222     993.8       46    SwPowerCap   |====================            |
    2801.318     1245     991.6       47    SwPowerCap   |====================            |
    2852.279     1245     991.6       47    SwPowerCap   |====================            |
    2903.088     1252     992.7       47    SwPowerCap   |====================            |
    2954.006     1252     992.7       47    SwPowerCap   |====================            |
    3005.016     1245     992.1       47    SwPowerCap   |====================            |
    3055.882     1245     992.1       47    SwPowerCap   |====================            |
    3106.824     1215     991.2       47    SwPowerCap   |====================            |
    3157.640     1215     991.2       47    SwPowerCap   |====================            |
    3208.625     1252     991.9       47    SwPowerCap   |====================            |
    3259.449     1252     991.9       47    SwPowerCap   |====================            |
    3310.393     1237     991.2       47    SwPowerCap   |====================            |
    3361.316     1237     991.2       47    SwPowerCap   |====================            |
    3412.343     1215     991.5       47    SwPowerCap   |====================            |
    3463.279     1215     991.5       47    SwPowerCap   |====================            |
    3516.265     1215     992.1       47    SwPowerCap   |====================            |
    3567.130     1215     992.1       47    SwPowerCap   |====================            |
    3618.158     1245     990.7       47    SwPowerCap   |====================            |
    3668.959     1170     990.7       47    SwPowerCap   |===================             |
    3720.022     1170     991.7       47    SwPowerCap   |===================             |
    3770.813     1170     991.7       47    SwPowerCap   |===================             |
    3821.837     1170     992.5       47    SwPowerCap   |===================             |
    3872.638     1170     990.5       47    SwPowerCap   |===================             |
    3923.534     1170     990.5       47    SwPowerCap   |===================             |
    3974.321     1170     990.4       47    SwPowerCap   |===================             |
    4025.317     1170     990.4       47    SwPowerCap   |===================             |
    4076.113     1215     990.6       47    SwPowerCap   |====================            |
Average Runtime: 49594.6 us
Average Throughput: 1418.88 TFLOP/s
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
Window: 4070.131 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4038 J (avg 992.2 W over window)
SM Clock: avg 1213.9 MHz sd 155.1 MHz min 1095 MHz max 1965 MHz
Power: avg 896.3 W min 229.105 W max 1021.47 W
Temp: avg 44.8 C min 28 C max 47 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.235     1965     229.1       28          none   |================================|
      55.349     1965     260.6       36          none   |================================|
     106.424     1965     260.6       36          none   |================================|
     156.550     1432     382.8       40    SwPowerCap   |=======================         |
     207.489     1432     382.8       40    SwPowerCap   |=======================         |
     257.584     1222     463.3       40    SwPowerCap   |====================            |
     308.519     1222     463.3       40    SwPowerCap   |====================            |
     358.720     1237     542.0       42    SwPowerCap   |====================            |
     409.581     1237     542.0       42    SwPowerCap   |====================            |
     459.812     1260     623.5       43    SwPowerCap   |=====================           |
     510.593     1260     623.5       43    SwPowerCap   |=====================           |
     560.826     1095     695.0       42    SwPowerCap   |==================              |
     611.546     1095     695.0       42    SwPowerCap   |==================              |
     661.844     1170     766.9       43    SwPowerCap   |===================             |
     712.611     1170     766.9       43    SwPowerCap   |===================             |
     762.891     1170     839.2       43    SwPowerCap   |===================             |
     813.699     1170     839.2       43    SwPowerCap   |===================             |
     863.931     1177     912.4       44    SwPowerCap   |===================             |
     914.806     1177     912.4       44    SwPowerCap   |===================             |
     965.918     1185     987.6       44    SwPowerCap   |===================             |
    1016.198     1185     987.6       44    SwPowerCap   |===================             |
    1066.283     1192    1021.5       44    SwPowerCap   |===================             |
    1117.256     1192    1021.5       44    SwPowerCap   |===================             |
    1168.362     1177     994.2       45    SwPowerCap   |===================             |
    1219.229     1177     994.2       45    SwPowerCap   |===================             |
    1269.321     1170     994.7       45    SwPowerCap   |===================             |
    1320.134     1170     994.7       45    SwPowerCap   |===================             |
    1370.374     1185     988.9       45    SwPowerCap   |===================             |
    1421.257     1185     988.9       45    SwPowerCap   |===================             |
    1471.420     1170     983.1       45    SwPowerCap   |===================             |
    1522.194     1170     983.1       45    SwPowerCap   |===================             |
    1573.183     1177     986.0       45    SwPowerCap   |===================             |
    1624.036     1177     986.0       45    SwPowerCap   |===================             |
    1675.023     1170     989.4       45    SwPowerCap   |===================             |
    1725.853     1170     989.4       45    SwPowerCap   |===================             |
    1776.904     1177     991.7       46    SwPowerCap   |===================             |
    1827.833     1177     991.7       46    SwPowerCap   |===================             |
    1878.863     1177     992.8       46    SwPowerCap   |===================             |
    1929.941     1177     992.8       46    SwPowerCap   |===================             |
    1980.926     1170     991.5       46    SwPowerCap   |===================             |
    2031.136     1170     991.5       46    SwPowerCap   |===================             |
    2082.083     1170     991.5       46    SwPowerCap   |===================             |
    2133.137     1170     991.5       46    SwPowerCap   |===================             |
    2184.078     1170     991.4       46    SwPowerCap   |===================             |
    2235.036     1170     991.4       46    SwPowerCap   |===================             |
    2285.926     1185     991.6       46    SwPowerCap   |===================             |
    2336.962     1185     991.6       46    SwPowerCap   |===================             |
    2387.879     1185     992.8       46    SwPowerCap   |===================             |
    2438.806     1185     992.8       46    SwPowerCap   |===================             |
    2489.722     1170     992.4       46    SwPowerCap   |===================             |
    2540.693     1170     992.4       46    SwPowerCap   |===================             |
    2591.697     1177     992.1       46    SwPowerCap   |===================             |
    2642.673     1177     992.1       46    SwPowerCap   |===================             |
    2693.659     1177     991.9       47    SwPowerCap   |===================             |
    2744.607     1177     991.9       47    SwPowerCap   |===================             |
    2795.569     1162     992.3       47    SwPowerCap   |===================             |
    2846.575     1162     992.3       47    SwPowerCap   |===================             |
    2897.520     1177     991.1       47    SwPowerCap   |===================             |
    2948.576     1177     991.1       47    SwPowerCap   |===================             |
    2999.543     1170     989.9       47    SwPowerCap   |===================             |
    3049.956     1170     989.9       47    SwPowerCap   |===================             |
    3101.064     1177     990.0       47    SwPowerCap   |===================             |
    3152.141     1177     990.0       47    SwPowerCap   |===================             |
    3203.104     1177     992.5       47    SwPowerCap   |===================             |
    3254.067     1162     992.5       47    SwPowerCap   |===================             |
    3305.109     1162     991.8       47    SwPowerCap   |===================             |
    3356.032     1170     991.1       47    SwPowerCap   |===================             |
    3407.025     1170     991.1       47    SwPowerCap   |===================             |
    3457.954     1170     990.8       47    SwPowerCap   |===================             |
    3508.991     1170     990.8       47    SwPowerCap   |===================             |
    3559.917     1177     990.8       47    SwPowerCap   |===================             |
    3610.803     1177     990.8       47    SwPowerCap   |===================             |
    3661.790     1185     991.1       47    SwPowerCap   |===================             |
    3712.741     1185     991.1       47    SwPowerCap   |===================             |
    3763.837     1177     990.8       47    SwPowerCap   |===================             |
    3814.716     1177     990.8       47    SwPowerCap   |===================             |
    3865.762     1177     990.5       47    SwPowerCap   |===================             |
    3916.735     1177     990.5       47    SwPowerCap   |===================             |
    3967.776     1170     991.1       47    SwPowerCap   |===================             |
    4018.790     1170     991.1       47    SwPowerCap   |===================             |
Average Runtime: 203.487 us
Average Throughput: 1350.83 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 4038.857 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4030 J (avg 997.9 W over window)
SM Clock: avg 1278.0 MHz sd 142.5 MHz min 1162 MHz max 1965 MHz
Power: avg 888.5 W min 235.505 W max 1024.55 W
Temp: avg 58.8 C min 43 C max 61 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.263     1965     235.5       43          none   |================================|
      51.955     1965     259.4       43          none   |================================|
     102.745     1965     259.4       43          none   |================================|
     153.818     1477     340.9       52          none   |========================        |
     204.697     1477     340.9       52          none   |========================        |
     255.764     1290     423.2       54    SwPowerCap   |=====================           |
     306.587     1290     423.2       54    SwPowerCap   |=====================           |
     356.652     1305     506.8       56    SwPowerCap   |=====================           |
     407.424     1305     506.8       56    SwPowerCap   |=====================           |
     458.528     1305     586.8       57    SwPowerCap   |=====================           |
     509.303     1305     586.8       57    SwPowerCap   |=====================           |
     559.366     1305     664.3       58    SwPowerCap   |=====================           |
     610.082     1305     664.3       58    SwPowerCap   |=====================           |
     660.296     1290     740.2       58    SwPowerCap   |=====================           |
     711.001     1290     740.2       58    SwPowerCap   |=====================           |
     761.114     1162     824.9       58    SwPowerCap   |===================             |
     811.816     1162     824.9       58    SwPowerCap   |===================             |
     861.900     1230     896.3       58    SwPowerCap   |====================            |
     912.663     1230     896.3       58    SwPowerCap   |====================            |
     962.722     1245     954.3       59    SwPowerCap   |====================            |
    1013.124     1245     954.3       59    SwPowerCap   |====================            |
    1063.267     1237    1024.5       59    SwPowerCap   |====================            |
    1114.055     1237    1024.5       59    SwPowerCap   |====================            |
    1164.169     1252    1006.0       59    SwPowerCap   |====================            |
    1215.009     1252    1006.0       59    SwPowerCap   |====================            |
    1265.169     1237    1002.3       59    SwPowerCap   |====================            |
    1316.008     1237    1002.3       59    SwPowerCap   |====================            |
    1366.054     1252     997.1       59    SwPowerCap   |====================            |
    1416.786     1252     997.1       59    SwPowerCap   |====================            |
    1466.865     1237     992.5       59    SwPowerCap   |====================            |
    1517.589     1237     992.5       59    SwPowerCap   |====================            |
    1567.734     1237     987.5       59    SwPowerCap   |====================            |
    1618.457     1237     987.5       59    SwPowerCap   |====================            |
    1668.522     1237     984.0       60    SwPowerCap   |====================            |
    1719.259     1237     984.0       60    SwPowerCap   |====================            |
    1769.376     1237     986.8       60    SwPowerCap   |====================            |
    1820.144     1237     986.8       60    SwPowerCap   |====================            |
    1870.188     1237     987.9       60    SwPowerCap   |====================            |
    1921.000     1237     987.9       60    SwPowerCap   |====================            |
    1971.106     1245     989.3       60    SwPowerCap   |====================            |
    2021.404     1245     989.3       60    SwPowerCap   |====================            |
    2071.530     1237     989.1       60    SwPowerCap   |====================            |
    2122.444     1237     989.1       60    SwPowerCap   |====================            |
    2172.576     1237     987.1       60    SwPowerCap   |====================            |
    2223.427     1237     987.1       60    SwPowerCap   |====================            |
    2273.536     1237     986.8       60    SwPowerCap   |====================            |
    2324.314     1245     986.8       60    SwPowerCap   |====================            |
    2374.382     1245     987.9       60    SwPowerCap   |====================            |
    2425.105     1237     987.9       60    SwPowerCap   |====================            |
    2475.273     1237     987.8       60    SwPowerCap   |====================            |
    2526.065     1237     989.1       60    SwPowerCap   |====================            |
    2576.179     1237     989.1       61    SwPowerCap   |====================            |
    2626.927     1245     990.1       61    SwPowerCap   |====================            |
    2676.996     1245     990.1       61    SwPowerCap   |====================            |
    2727.778     1237     989.1       61    SwPowerCap   |====================            |
    2777.833     1237     989.1       61    SwPowerCap   |====================            |
    2828.656     1237     988.6       61    SwPowerCap   |====================            |
    2878.765     1237     988.6       61    SwPowerCap   |====================            |
    2929.608     1237     987.6       61    SwPowerCap   |====================            |
    2979.698     1237     987.6       61    SwPowerCap   |====================            |
    3030.117     1245     987.7       61    SwPowerCap   |====================            |
    3080.257     1245     987.7       61    SwPowerCap   |====================            |
    3131.045     1237     988.1       61    SwPowerCap   |====================            |
    3181.162     1237     988.1       61    SwPowerCap   |====================            |
    3231.988     1252     988.3       61    SwPowerCap   |====================            |
    3282.154     1252     988.3       61    SwPowerCap   |====================            |
    3332.926     1237     987.5       61    SwPowerCap   |====================            |
    3383.058     1237     987.5       61    SwPowerCap   |====================            |
    3433.791     1245     988.1       61    SwPowerCap   |====================            |
    3483.845     1245     988.1       61    SwPowerCap   |====================            |
    3534.504     1237     987.3       61    SwPowerCap   |====================            |
    3584.573     1237     987.3       61    SwPowerCap   |====================            |
    3635.325     1237     987.0       61    SwPowerCap   |====================            |
    3685.382     1237     987.0       61    SwPowerCap   |====================            |
    3736.267     1215     988.0       61    SwPowerCap   |====================            |
    3786.384     1215     988.0       61    SwPowerCap   |====================            |
    3837.205     1237     987.6       61    SwPowerCap   |====================            |
    3887.260     1237     987.6       61    SwPowerCap   |====================            |
    3938.160     1245     988.0       61    SwPowerCap   |====================            |
    3988.242     1245     988.0       61    SwPowerCap   |====================            |
Average Runtime: 202.897 us
Average Throughput: 1354.76 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 4064.169 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4027 J (avg 990.9 W over window)
SM Clock: avg 1309.3 MHz sd 145.9 MHz min 1222 MHz max 1965 MHz
Power: avg 891.2 W min 217.755 W max 1009.3 W
Temp: avg 52.0 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.266     1965     217.8       35          none   |================================|
      55.565     1965     217.8       35          none   |================================|
     106.560     1912     275.6       45          none   |=============================== |
     157.521     1912     275.6       45          none   |=============================== |
     208.535     1237     363.8       45    SwPowerCap   |====================            |
     259.597     1237     363.8       45    SwPowerCap   |====================            |
     309.657     1335     446.9       47    SwPowerCap   |======================          |
     360.692     1312     446.9       47    SwPowerCap   |=====================           |
     410.762     1312     531.6       49    SwPowerCap   |=====================           |
     461.774     1342     531.6       49    SwPowerCap   |======================          |
     512.804     1342     615.1       49    SwPowerCap   |======================          |
     563.770     1222     690.2       49    SwPowerCap   |====================            |
     614.854     1222     690.2       50    SwPowerCap   |====================            |
     665.817     1252     762.2       50    SwPowerCap   |====================            |
     716.895     1252     762.2       50    SwPowerCap   |====================            |
     767.939     1282     836.4       50    SwPowerCap   |=====================           |
     818.891     1282     836.4       50    SwPowerCap   |=====================           |
     869.915     1282     910.5       52    SwPowerCap   |=====================           |
     920.848     1282     910.5       52    SwPowerCap   |=====================           |
     971.914     1282     985.7       52    SwPowerCap   |=====================           |
    1022.396     1282     985.7       52    SwPowerCap   |=====================           |
    1073.468     1282    1009.3       52    SwPowerCap   |=====================           |
    1124.518     1282    1009.3       52    SwPowerCap   |=====================           |
    1175.518     1282    1001.6       52    SwPowerCap   |=====================           |
    1226.552     1282    1001.6       52    SwPowerCap   |=====================           |
    1277.565     1252     996.9       53    SwPowerCap   |====================            |
    1328.618     1252     996.9       53    SwPowerCap   |====================            |
    1379.585     1267     992.4       53    SwPowerCap   |=====================           |
    1429.673     1267     992.4       53    SwPowerCap   |=====================           |
    1480.549     1282     988.9       53    SwPowerCap   |=====================           |
    1531.562     1282     988.9       53    SwPowerCap   |=====================           |
    1582.552     1282     990.6       53    SwPowerCap   |=====================           |
    1633.506     1282     990.6       53    SwPowerCap   |=====================           |
    1684.519     1267     992.8       54    SwPowerCap   |=====================           |
    1735.374     1267     992.8       54    SwPowerCap   |=====================           |
    1786.329     1282     994.2       54    SwPowerCap   |=====================           |
    1837.188     1282     994.2       54    SwPowerCap   |=====================           |
    1888.082     1282     995.0       54    SwPowerCap   |=====================           |
    1938.989     1282     995.0       54    SwPowerCap   |=====================           |
    1989.894     1282     993.8       54    SwPowerCap   |=====================           |
    2039.976     1282     993.8       54    SwPowerCap   |=====================           |
    2090.837     1282     993.4       54    SwPowerCap   |=====================           |
    2141.844     1282     993.4       54    SwPowerCap   |=====================           |
    2192.640     1282     993.2       54    SwPowerCap   |=====================           |
    2243.622     1282     993.2       54    SwPowerCap   |=====================           |
    2294.395     1282     994.3       54    SwPowerCap   |=====================           |
    2344.534     1282     994.3       54    SwPowerCap   |=====================           |
    2395.189     1297     994.4       54    SwPowerCap   |=====================           |
    2445.354     1297     994.4       54    SwPowerCap   |=====================           |
    2496.045     1252     992.9       54    SwPowerCap   |====================            |
    2546.113     1252     992.9       54    SwPowerCap   |====================            |
    2596.854     1290     992.9       54    SwPowerCap   |=====================           |
    2646.943     1290     992.9       54    SwPowerCap   |=====================           |
    2697.778     1267     993.0       54    SwPowerCap   |=====================           |
    2748.818     1267     993.0       54    SwPowerCap   |=====================           |
    2799.705     1267     992.9       54    SwPowerCap   |=====================           |
    2850.770     1267     992.9       54    SwPowerCap   |=====================           |
    2901.630     1290     992.5       54    SwPowerCap   |=====================           |
    2951.695     1290     992.5       54    SwPowerCap   |=====================           |
    3002.541     1282     993.2       54    SwPowerCap   |=====================           |
    3053.043     1282     993.2       54    SwPowerCap   |=====================           |
    3103.891     1282     993.2       54    SwPowerCap   |=====================           |
    3153.971     1282     993.2       54    SwPowerCap   |=====================           |
    3204.800     1267     992.7       54    SwPowerCap   |=====================           |
    3254.971     1267     992.7       54    SwPowerCap   |=====================           |
    3305.807     1260     992.6       54    SwPowerCap   |=====================           |
    3355.919     1260     992.6       54    SwPowerCap   |=====================           |
    3406.853     1267     993.8       54    SwPowerCap   |=====================           |
    3457.016     1267     993.8       54    SwPowerCap   |=====================           |
    3507.749     1282     993.0       54    SwPowerCap   |=====================           |
    3557.839     1282     993.0       54    SwPowerCap   |=====================           |
    3608.551     1267     993.4       54    SwPowerCap   |=====================           |
    3659.655     1267     993.4       54    SwPowerCap   |=====================           |
    3710.344     1282     992.8       54    SwPowerCap   |=====================           |
    3760.556     1282     992.8       54    SwPowerCap   |=====================           |
    3811.261     1252     991.7       53    SwPowerCap   |====================            |
    3862.346     1252     991.7       53    SwPowerCap   |====================            |
    3913.111     1282     992.4       53    SwPowerCap   |=====================           |
    3963.202     1267     992.4       53    SwPowerCap   |=====================           |
    4013.713     1267     992.6       53    SwPowerCap   |=====================           |
Average Runtime: 202.562 us
Average Throughput: 1357.01 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3915.045 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3857 J (avg 985.3 W over window)
SM Clock: avg 1348.6 MHz sd 117.4 MHz min 1237 MHz max 1965 MHz
Power: avg 890.1 W min 240.531 W max 1010.38 W
Temp: avg 47.6 C min 32 C max 49 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       2.689     1965     240.5       32          none   |================================|
      59.262     1965     240.5       32          none   |================================|
     109.693     1665     320.2       41          none   |===========================     |
     160.963     1665     320.2       41          none   |===========================     |
     212.245     1237     401.3       42    SwPowerCap   |====================            |
     264.208     1237     401.3       42    SwPowerCap   |====================            |
     316.498     1380     477.9       44    SwPowerCap   |======================          |
     368.261     1380     477.9       44    SwPowerCap   |======================          |
     419.846     1380     560.0       46    SwPowerCap   |======================          |
     471.538     1380     560.0       46    SwPowerCap   |======================          |
     524.300     1260     630.3       46    SwPowerCap   |=====================           |
     576.363     1260     630.3       46    SwPowerCap   |=====================           |
     627.776     1312     705.7       46    SwPowerCap   |=====================           |
     678.864     1312     705.7       46    SwPowerCap   |=====================           |
     729.526     1305     780.2       47    SwPowerCap   |=====================           |
     781.452     1305     780.2       47    SwPowerCap   |=====================           |
     833.162     1327     853.7       47    SwPowerCap   |======================          |
     885.463     1327     853.7       47    SwPowerCap   |======================          |
     936.839     1335     930.0       48    SwPowerCap   |======================          |
     988.099     1327    1006.2       48    SwPowerCap   |======================          |
    1039.213     1327    1006.2       48    SwPowerCap   |======================          |
    1090.749     1327    1010.4       48    SwPowerCap   |======================          |
    1142.296     1327    1010.4       48    SwPowerCap   |======================          |
    1193.862     1327     998.4       48    SwPowerCap   |======================          |
    1246.103     1327     998.4       48    SwPowerCap   |======================          |
    1298.956     1320     995.6       48    SwPowerCap   |=====================           |
    1350.357     1320     995.6       48    SwPowerCap   |=====================           |
    1402.679     1320     991.7       49    SwPowerCap   |=====================           |
    1453.780     1320     991.7       49    SwPowerCap   |=====================           |
    1506.178     1327     993.8       49    SwPowerCap   |======================          |
    1557.032     1327     993.8       49    SwPowerCap   |======================          |
    1607.421     1305     995.2       49    SwPowerCap   |=====================           |
    1658.777     1305     995.2       49    SwPowerCap   |=====================           |
    1710.008     1327     995.7       49    SwPowerCap   |======================          |
    1762.052     1327     995.7       49    SwPowerCap   |======================          |
    1813.456     1327     997.0       49    SwPowerCap   |======================          |
    1864.552     1327     997.0       49    SwPowerCap   |======================          |
    1915.616     1327     996.1       49    SwPowerCap   |======================          |
    1967.175     1327     996.1       49    SwPowerCap   |======================          |
    2018.938     1327     995.6       49    SwPowerCap   |======================          |
    2070.605     1327     995.6       49    SwPowerCap   |======================          |
    2122.393     1327     995.1       49    SwPowerCap   |======================          |
    2173.976     1327     995.1       49    SwPowerCap   |======================          |
    2224.893     1327     994.6       49    SwPowerCap   |======================          |
    2276.852     1327     994.6       49    SwPowerCap   |======================          |
    2328.114     1327     994.8       49    SwPowerCap   |======================          |
    2380.900     1327     994.8       49    SwPowerCap   |======================          |
    2432.765     1327     995.2       49    SwPowerCap   |======================          |
    2484.684     1327     995.2       49    SwPowerCap   |======================          |
    2536.117     1327     995.3       49    SwPowerCap   |======================          |
    2588.063     1320     995.3       49    SwPowerCap   |=====================           |
    2639.016     1320     994.9       49    SwPowerCap   |=====================           |
    2689.401     1327     994.7       49    SwPowerCap   |======================          |
    2741.598     1327     994.7       49    SwPowerCap   |======================          |
    2792.466     1327     994.6       49    SwPowerCap   |======================          |
    2842.858     1327     994.6       49    SwPowerCap   |======================          |
    2893.606     1327     994.6       49    SwPowerCap   |======================          |
    2944.552     1327     994.6       49    SwPowerCap   |======================          |
    2995.338     1327     994.7       49    SwPowerCap   |======================          |
    3046.026     1327     994.7       49    SwPowerCap   |======================          |
    3096.617     1327     995.1       49    SwPowerCap   |======================          |
    3147.841     1327     995.1       49    SwPowerCap   |======================          |
    3199.023     1327     995.6       49    SwPowerCap   |======================          |
    3249.888     1327     995.6       49    SwPowerCap   |======================          |
    3300.507     1327     995.4       49    SwPowerCap   |======================          |
    3351.444     1327     995.4       49    SwPowerCap   |======================          |
    3401.986     1320     995.2       49    SwPowerCap   |=====================           |
    3452.377     1320     995.2       49    SwPowerCap   |=====================           |
    3503.962     1327     995.2       49    SwPowerCap   |======================          |
    3555.616     1327     995.2       49    SwPowerCap   |======================          |
    3606.604     1305     994.6       49    SwPowerCap   |=====================           |
    3657.158     1305     994.6       49    SwPowerCap   |=====================           |
    3707.914     1327     994.8       49    SwPowerCap   |======================          |
    3758.204     1327     994.8       49    SwPowerCap   |======================          |
    3809.209     1327     995.0       49    SwPowerCap   |======================          |
    3860.759     1327     995.0       49    SwPowerCap   |======================          |
Average Runtime: 195.893 us
Average Throughput: 1403.21 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 4115.911 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4067 J (avg 988.3 W over window)
SM Clock: avg 1230.2 MHz sd 122.7 MHz min 1147 MHz max 1965 MHz
Power: avg 896.0 W min 253.56 W max 1019.02 W
Temp: avg 50.3 C min 35 C max 53 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.374     1965     253.6       35          none   |================================|
      74.553     1965     253.6       35          none   |================================|
     125.737     1297     342.4       44    SwPowerCap   |=====================           |
     176.054     1297     342.4       44    SwPowerCap   |=====================           |
     226.624     1230     422.9       45    SwPowerCap   |====================            |
     277.297     1230     422.9       45    SwPowerCap   |====================            |
     328.082     1282     484.1       47    SwPowerCap   |=====================           |
     378.515     1282     484.1       47    SwPowerCap   |=====================           |
     428.816     1297     563.1       48    SwPowerCap   |=====================           |
     479.155     1297     563.1       48    SwPowerCap   |=====================           |
     529.444     1147     638.6       49    SwPowerCap   |===================             |
     579.810     1147     638.6       49    SwPowerCap   |===================             |
     630.215     1192     722.4       49    SwPowerCap   |===================             |
     680.694     1192     722.4       49    SwPowerCap   |===================             |
     731.044     1252     799.0       49    SwPowerCap   |====================            |
     781.455     1252     799.0       49    SwPowerCap   |====================            |
     831.817     1222     869.8       50    SwPowerCap   |====================            |
     882.217     1222     869.8       50    SwPowerCap   |====================            |
     932.530     1252     944.9       50    SwPowerCap   |====================            |
     982.778     1252     944.9       50    SwPowerCap   |====================            |
    1032.971     1215    1019.0       50    SwPowerCap   |====================            |
    1083.352     1215    1019.0       50    SwPowerCap   |====================            |
    1133.700     1170    1002.2       50    SwPowerCap   |===================             |
    1184.078     1170    1002.2       50    SwPowerCap   |===================             |
    1234.529     1185     998.5       50    SwPowerCap   |===================             |
    1285.071     1185     998.5       50    SwPowerCap   |===================             |
    1335.369     1230     995.9       51    SwPowerCap   |====================            |
    1385.903     1230     995.9       51    SwPowerCap   |====================            |
    1436.202     1200     991.3       51    SwPowerCap   |====================            |
    1486.533     1200     991.3       51    SwPowerCap   |====================            |
    1536.899     1192     989.6       51    SwPowerCap   |===================             |
    1588.104     1192     989.6       51    SwPowerCap   |===================             |
    1638.532     1192     992.5       51    SwPowerCap   |===================             |
    1688.783     1192     992.5       51    SwPowerCap   |===================             |
    1739.224     1185     993.5       51    SwPowerCap   |===================             |
    1789.651     1185     993.5       51    SwPowerCap   |===================             |
    1840.073     1237     992.5       51    SwPowerCap   |====================            |
    1890.611     1237     992.5       51    SwPowerCap   |====================            |
    1941.122     1252     990.5       51    SwPowerCap   |====================            |
    1991.565     1252     990.5       51    SwPowerCap   |====================            |
    2041.913     1237     989.4       51    SwPowerCap   |====================            |
    2092.183     1237     989.4       51    SwPowerCap   |====================            |
    2142.787     1170     990.2       51    SwPowerCap   |===================             |
    2194.041     1170     990.2       51    SwPowerCap   |===================             |
    2244.255     1170     990.2       51    SwPowerCap   |===================             |
    2294.645     1170     990.2       51    SwPowerCap   |===================             |
    2344.973     1215     989.1       51    SwPowerCap   |====================            |
    2395.481     1215     989.1       51    SwPowerCap   |====================            |
    2445.671     1252     988.5       52    SwPowerCap   |====================            |
    2496.255     1252     988.5       52    SwPowerCap   |====================            |
    2546.777     1162     990.4       52    SwPowerCap   |===================             |
    2597.023     1162     990.4       52    SwPowerCap   |===================             |
    2647.446     1222     988.5       52    SwPowerCap   |====================            |
    2697.818     1222     988.5       52    SwPowerCap   |====================            |
    2748.121     1147     991.5       52    SwPowerCap   |===================             |
    2799.415     1147     991.5       52    SwPowerCap   |===================             |
    2849.696     1170     991.4       52    SwPowerCap   |===================             |
    2900.183     1170     991.4       52    SwPowerCap   |===================             |
    2950.637     1237     991.1       52    SwPowerCap   |====================            |
    3001.256     1237     991.1       52    SwPowerCap   |====================            |
    3051.680     1222     989.5       52    SwPowerCap   |====================            |
    3102.080     1222     989.5       52    SwPowerCap   |====================            |
    3152.415     1215     988.6       52    SwPowerCap   |====================            |
    3203.625     1215     988.6       52    SwPowerCap   |====================            |
    3254.918     1185     987.8       52    SwPowerCap   |===================             |
    3306.066     1185     987.8       52    SwPowerCap   |===================             |
    3357.245     1230     989.4       52    SwPowerCap   |====================            |
    3407.431     1230     989.4       52    SwPowerCap   |====================            |
    3457.629     1237     989.5       52    SwPowerCap   |====================            |
    3507.914     1237     989.5       52    SwPowerCap   |====================            |
    3558.360     1170     989.0       53    SwPowerCap   |===================             |
    3608.805     1170     989.0       53    SwPowerCap   |===================             |
    3659.307     1192     989.9       52    SwPowerCap   |===================             |
    3709.809     1192     989.9       52    SwPowerCap   |===================             |
    3760.349     1192     988.0       52    SwPowerCap   |===================             |
    3810.657     1192     988.0       52    SwPowerCap   |===================             |
    3861.048     1192     987.4       52    SwPowerCap   |===================             |
    3912.185     1237     988.8       52    SwPowerCap   |====================            |
    3962.445     1237     988.8       53    SwPowerCap   |====================            |
    4013.469     1170     989.0       53    SwPowerCap   |===================             |
    4063.943     1170     989.0       53    SwPowerCap   |===================             |
Average Runtime: 205.916 us
Average Throughput: 1334.91 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3972.288 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3938 J (avg 991.4 W over window)
SM Clock: avg 1341.7 MHz sd 128.6 MHz min 1207 MHz max 1965 MHz
Power: avg 891.4 W min 246.397 W max 1019 W
Temp: avg 48.4 C min 33 C max 51 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.398     1965     246.4       33          none   |================================|
      60.256     1965     274.4       38          none   |================================|
     111.303     1965     274.4       38          none   |================================|
     162.412     1455     371.3       43          none   |========================        |
     213.388     1455     371.3       43          none   |========================        |
     263.693     1305     444.3       44    SwPowerCap   |=====================           |
     314.636     1305     444.3       44    SwPowerCap   |=====================           |
     365.183     1342     525.1       46    SwPowerCap   |======================          |
     416.233     1342     525.1       46    SwPowerCap   |======================          |
     466.792     1365     603.5       47    SwPowerCap   |======================          |
     517.832     1365     603.5       47    SwPowerCap   |======================          |
     568.031     1207     672.5       46    SwPowerCap   |====================            |
     619.041     1207     672.5       46    SwPowerCap   |====================            |
     669.465     1320     746.1       47    SwPowerCap   |=====================           |
     720.528     1320     746.1       47    SwPowerCap   |=====================           |
     771.020     1312     820.6       47    SwPowerCap   |=====================           |
     821.947     1312     820.6       47    SwPowerCap   |=====================           |
     872.548     1327     895.6       48    SwPowerCap   |======================          |
     923.431     1327     895.6       48    SwPowerCap   |======================          |
     973.886     1327     970.6       48    SwPowerCap   |======================          |
    1024.685     1327     970.6       48    SwPowerCap   |======================          |
    1075.904     1327    1019.0       48    SwPowerCap   |======================          |
    1126.778     1327    1019.0       48    SwPowerCap   |======================          |
    1177.948     1305    1001.9       49    SwPowerCap   |=====================           |
    1228.950     1305    1001.9       49    SwPowerCap   |=====================           |
    1279.392     1297     998.4       49    SwPowerCap   |=====================           |
    1330.214     1297     998.4       49    SwPowerCap   |=====================           |
    1380.739     1305     995.8       49    SwPowerCap   |=====================           |
    1431.674     1305     995.8       49    SwPowerCap   |=====================           |
    1482.191     1320     990.4       49    SwPowerCap   |=====================           |
    1533.246     1320     990.4       49    SwPowerCap   |=====================           |
    1583.625     1327     993.0       49    SwPowerCap   |======================          |
    1634.574     1327     993.0       49    SwPowerCap   |======================          |
    1684.954     1327     993.4       49    SwPowerCap   |======================          |
    1735.949     1327     993.4       49    SwPowerCap   |======================          |
    1786.401     1327     993.2       49    SwPowerCap   |======================          |
    1837.379     1327     993.2       49    SwPowerCap   |======================          |
    1887.939     1305     993.2       49    SwPowerCap   |=====================           |
    1938.893     1305     993.2       49    SwPowerCap   |=====================           |
    1989.396     1305     993.2       49    SwPowerCap   |=====================           |
    2040.512     1327     992.2       49    SwPowerCap   |======================          |
    2090.752     1327     992.2       50    SwPowerCap   |======================          |
    2141.640     1327     991.6       50    SwPowerCap   |======================          |
    2192.830     1327     991.6       50    SwPowerCap   |======================          |
    2243.944     1305     991.6       50    SwPowerCap   |=====================           |
    2294.136     1305     991.5       50    SwPowerCap   |=====================           |
    2344.954     1297     991.4       50    SwPowerCap   |=====================           |
    2395.387     1297     991.4       50    SwPowerCap   |=====================           |
    2446.230     1305     991.9       50    SwPowerCap   |=====================           |
    2496.726     1305     991.9       50    SwPowerCap   |=====================           |
    2547.630     1320     991.6       50    SwPowerCap   |=====================           |
    2598.047     1320     991.6       50    SwPowerCap   |=====================           |
    2649.026     1305     992.4       50    SwPowerCap   |=====================           |
    2699.535     1305     992.4       50    SwPowerCap   |=====================           |
    2750.538     1297     991.9       50    SwPowerCap   |=====================           |
    2800.971     1297     991.9       50    SwPowerCap   |=====================           |
    2852.040     1305     991.9       50    SwPowerCap   |=====================           |
    2902.599     1305     991.9       50    SwPowerCap   |=====================           |
    2953.582     1305     991.1       50    SwPowerCap   |=====================           |
    3004.604     1305     991.1       50    SwPowerCap   |=====================           |
    3055.619     1327     991.2       50    SwPowerCap   |======================          |
    3105.868     1327     991.2       50    SwPowerCap   |======================          |
    3156.906     1312     991.2       50    SwPowerCap   |=====================           |
    3208.227     1312     991.2       50    SwPowerCap   |=====================           |
    3259.250     1327     991.4       50    SwPowerCap   |======================          |
    3310.472     1327     991.4       50    SwPowerCap   |======================          |
    3360.654     1312     992.0       50    SwPowerCap   |=====================           |
    3410.835     1312     992.0       50    SwPowerCap   |=====================           |
    3461.957     1305     992.6       51    SwPowerCap   |=====================           |
    3512.169     1305     992.6       51    SwPowerCap   |=====================           |
    3563.356     1327     992.4       51    SwPowerCap   |======================          |
    3614.448     1327     992.4       51    SwPowerCap   |======================          |
    3665.576     1297     991.4       51    SwPowerCap   |=====================           |
    3716.628     1297     991.4       51    SwPowerCap   |=====================           |
    3767.670     1320     991.1       51    SwPowerCap   |=====================           |
    3818.730     1320     991.1       51    SwPowerCap   |=====================           |
    3869.688     1305     991.3       51    SwPowerCap   |=====================           |
    3920.864     1305     991.3       51    SwPowerCap   |=====================           |
Average Runtime: 197.35 us
Average Throughput: 1392.85 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3940.753 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3882 J (avg 985.2 W over window)
SM Clock: avg 1350.0 MHz sd 126.7 MHz min 1297 MHz max 1965 MHz
Power: avg 894.2 W min 241.436 W max 1017.22 W
Temp: avg 45.2 C min 30 C max 47 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.638     1965     241.4       30          none   |================================|
      85.480     1965     291.1       38          none   |================================|
     136.362     1965     291.1       38          none   |================================|
     186.741     1440     379.3       41    SwPowerCap   |=======================         |
     237.838     1440     379.3       41    SwPowerCap   |=======================         |
     288.050     1372     456.3       42    SwPowerCap   |======================          |
     338.864     1372     456.3       42    SwPowerCap   |======================          |
     389.068     1365     537.3       43    SwPowerCap   |======================          |
     439.842     1365     537.3       43    SwPowerCap   |======================          |
     490.116     1365     619.6       44    SwPowerCap   |======================          |
     540.951     1365     619.6       44    SwPowerCap   |======================          |
     591.075     1342     687.4       43    SwPowerCap   |======================          |
     641.791     1342     687.4       43    SwPowerCap   |======================          |
     691.925     1312     763.0       44    SwPowerCap   |=====================           |
     742.787     1312     763.0       44    SwPowerCap   |=====================           |
     793.033     1312     835.9       45    SwPowerCap   |=====================           |
     843.917     1312     835.9       45    SwPowerCap   |=====================           |
     894.353     1342     911.0       45    SwPowerCap   |======================          |
     945.221     1342     911.0       45    SwPowerCap   |======================          |
     995.594     1350     987.5       45    SwPowerCap   |======================          |
    1046.537     1350     987.5       45    SwPowerCap   |======================          |
    1096.809     1312    1017.2       45    SwPowerCap   |=====================           |
    1147.664     1312    1017.2       45    SwPowerCap   |=====================           |
    1197.939     1342    1002.4       45    SwPowerCap   |======================          |
    1248.944     1342    1002.4       45    SwPowerCap   |======================          |
    1299.260     1335     999.0       45    SwPowerCap   |======================          |
    1350.135     1335     999.0       45    SwPowerCap   |======================          |
    1400.496     1297     994.8       46    SwPowerCap   |=====================           |
    1451.257     1297     994.8       46    SwPowerCap   |=====================           |
    1501.574     1297     988.9       46    SwPowerCap   |=====================           |
    1552.333     1297     988.9       46    SwPowerCap   |=====================           |
    1602.615     1312     992.0       46    SwPowerCap   |=====================           |
    1653.370     1312     992.0       46    SwPowerCap   |=====================           |
    1703.582     1327     992.5       46    SwPowerCap   |======================          |
    1754.473     1327     992.5       46    SwPowerCap   |======================          |
    1804.598     1327     994.4       46    SwPowerCap   |======================          |
    1855.465     1327     994.4       46    SwPowerCap   |======================          |
    1905.740     1327     994.5       46    SwPowerCap   |======================          |
    1956.668     1327     994.5       46    SwPowerCap   |======================          |
    2007.447     1327     993.8       46    SwPowerCap   |======================          |
    2058.388     1327     993.8       46    SwPowerCap   |======================          |
    2108.713     1312     993.5       46    SwPowerCap   |=====================           |
    2159.630     1312     993.5       46    SwPowerCap   |=====================           |
    2210.741     1305     993.5       46    SwPowerCap   |=====================           |
    2261.760     1305     993.5       46    SwPowerCap   |=====================           |
    2312.827     1297     994.0       46    SwPowerCap   |=====================           |
    2363.756     1297     994.0       46    SwPowerCap   |=====================           |
    2414.770     1335     991.7       46    SwPowerCap   |======================          |
    2465.769     1335     991.7       46    SwPowerCap   |======================          |
    2516.872     1312     991.9       46    SwPowerCap   |=====================           |
    2567.824     1312     991.9       46    SwPowerCap   |=====================           |
    2617.959     1327     993.4       46    SwPowerCap   |======================          |
    2668.983     1297     993.4       46    SwPowerCap   |=====================           |
    2719.109     1297     993.8       47    SwPowerCap   |=====================           |
    2770.200     1305     993.8       47    SwPowerCap   |=====================           |
    2821.283     1305     993.2       47    SwPowerCap   |=====================           |
    2871.399     1305     992.6       47    SwPowerCap   |=====================           |
    2922.293     1305     992.6       47    SwPowerCap   |=====================           |
    2973.390     1320     991.9       47    SwPowerCap   |=====================           |
    3024.102     1320     991.9       47    SwPowerCap   |=====================           |
    3075.043     1305     992.6       47    SwPowerCap   |=====================           |
    3125.991     1305     992.6       47    SwPowerCap   |=====================           |
    3176.906     1312     991.9       47    SwPowerCap   |=====================           |
    3228.053     1312     991.9       47    SwPowerCap   |=====================           |
    3279.000     1312     992.2       47    SwPowerCap   |=====================           |
    3330.136     1312     992.2       47    SwPowerCap   |=====================           |
    3381.069     1305     993.4       47    SwPowerCap   |=====================           |
    3432.119     1305     993.4       47    SwPowerCap   |=====================           |
    3483.104     1320     992.7       47    SwPowerCap   |=====================           |
    3534.113     1320     992.7       47    SwPowerCap   |=====================           |
    3585.185     1327     992.9       47    SwPowerCap   |======================          |
    3636.062     1327     992.9       47    SwPowerCap   |======================          |
    3687.156     1312     991.7       47    SwPowerCap   |=====================           |
    3737.982     1312     991.7       47    SwPowerCap   |=====================           |
    3789.051     1327     992.8       47    SwPowerCap   |======================          |
    3839.792     1327     992.8       47    SwPowerCap   |======================          |
    3889.895     1305     993.6       47    SwPowerCap   |=====================           |
Average Runtime: 195.73 us
Average Throughput: 1404.37 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 4012.670 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3965 J (avg 988.4 W over window)
SM Clock: avg 1334.9 MHz sd 149.8 MHz min 1260 MHz max 1965 MHz
Power: avg 895.5 W min 250.698 W max 1034.44 W
Temp: avg 57.8 C min 42 C max 61 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.941     1965     250.7       42          none   |================================|
      55.245     1965     250.7       42          none   |================================|
     105.686     1965     310.7       42          none   |================================|
     156.549     1965     310.7       42          none   |================================|
     206.782     1500     406.9       53    SwPowerCap   |========================        |
     257.704     1500     406.9       53    SwPowerCap   |========================        |
     307.811     1350     468.2       53    SwPowerCap   |======================          |
     358.654     1350     468.2       53    SwPowerCap   |======================          |
     408.817     1335     562.2       55    SwPowerCap   |======================          |
     459.594     1335     562.2       55    SwPowerCap   |======================          |
     509.946     1350     643.2       56    SwPowerCap   |======================          |
     560.768     1350     643.2       56    SwPowerCap   |======================          |
     611.172     1260     711.8       56    SwPowerCap   |=====================           |
     662.041     1290     711.8       56    SwPowerCap   |=====================           |
     712.486     1290     770.0       56    SwPowerCap   |=====================           |
     763.429     1290     843.6       57    SwPowerCap   |=====================           |
     813.783     1290     843.6       57    SwPowerCap   |=====================           |
     864.828     1282     917.3       57    SwPowerCap   |=====================           |
     915.117     1282     917.3       57    SwPowerCap   |=====================           |
     966.131     1297     992.3       58    SwPowerCap   |=====================           |
    1016.950     1297     992.3       58    SwPowerCap   |=====================           |
    1067.932     1290    1034.4       58    SwPowerCap   |=====================           |
    1118.273     1290    1034.4       58    SwPowerCap   |=====================           |
    1169.294     1297    1001.7       58    SwPowerCap   |=====================           |
    1220.487     1297    1001.7       58    SwPowerCap   |=====================           |
    1271.510     1290     999.3       58    SwPowerCap   |=====================           |
    1322.511     1290     999.3       58    SwPowerCap   |=====================           |
    1373.671     1290     993.7       59    SwPowerCap   |=====================           |
    1424.765     1290     993.7       59    SwPowerCap   |=====================           |
    1474.941     1290     988.1       59    SwPowerCap   |=====================           |
    1526.121     1290     988.1       59    SwPowerCap   |=====================           |
    1577.225     1297     993.0       59    SwPowerCap   |=====================           |
    1628.370     1297     993.0       59    SwPowerCap   |=====================           |
    1678.533     1290     995.1       59    SwPowerCap   |=====================           |
    1729.470     1290     995.1       59    SwPowerCap   |=====================           |
    1780.467     1290     995.7       59    SwPowerCap   |=====================           |
    1830.958     1290     995.7       59    SwPowerCap   |=====================           |
    1882.760     1290     996.3       59    SwPowerCap   |=====================           |
    1935.028     1290     996.3       59    SwPowerCap   |=====================           |
    1985.409     1297     996.1       59    SwPowerCap   |=====================           |
    2035.781     1297     996.1       59    SwPowerCap   |=====================           |
    2086.059     1297     995.3       59    SwPowerCap   |=====================           |
    2136.907     1297     995.3       59    SwPowerCap   |=====================           |
    2187.117     1290     995.2       59    SwPowerCap   |=====================           |
    2237.949     1290     995.2       59    SwPowerCap   |=====================           |
    2288.318     1290     995.2       60    SwPowerCap   |=====================           |
    2339.132     1290     995.2       60    SwPowerCap   |=====================           |
    2389.372     1290     995.5       60    SwPowerCap   |=====================           |
    2440.116     1290     995.5       60    SwPowerCap   |=====================           |
    2490.280     1297     995.2       60    SwPowerCap   |=====================           |
    2541.068     1297     995.2       60    SwPowerCap   |=====================           |
    2591.530     1290     994.8       60    SwPowerCap   |=====================           |
    2642.411     1290     994.8       60    SwPowerCap   |=====================           |
    2692.695     1290     994.2       60    SwPowerCap   |=====================           |
    2743.578     1290     994.2       60    SwPowerCap   |=====================           |
    2794.377     1297     993.9       60    SwPowerCap   |=====================           |
    2845.415     1297     993.9       60    SwPowerCap   |=====================           |
    2896.133     1297     993.7       60    SwPowerCap   |=====================           |
    2947.271     1297     993.7       60    SwPowerCap   |=====================           |
    2997.968     1297     993.4       60    SwPowerCap   |=====================           |
    3048.813     1297     993.4       60    SwPowerCap   |=====================           |
    3099.120     1290     993.5       60    SwPowerCap   |=====================           |
    3149.947     1290     993.5       60    SwPowerCap   |=====================           |
    3200.110     1290     993.4       60    SwPowerCap   |=====================           |
    3250.869     1290     993.4       60    SwPowerCap   |=====================           |
    3301.139     1290     993.2       60    SwPowerCap   |=====================           |
    3351.882     1290     993.2       60    SwPowerCap   |=====================           |
    3403.058     1297     993.0       60    SwPowerCap   |=====================           |
    3453.812     1297     993.0       60    SwPowerCap   |=====================           |
    3504.145     1290     992.9       60    SwPowerCap   |=====================           |
    3554.891     1290     992.9       60    SwPowerCap   |=====================           |
    3605.239     1290     993.1       60    SwPowerCap   |=====================           |
    3656.059     1290     993.1       60    SwPowerCap   |=====================           |
    3706.325     1290     993.6       61    SwPowerCap   |=====================           |
    3757.229     1290     993.6       61    SwPowerCap   |=====================           |
    3807.738     1290     993.9       61    SwPowerCap   |=====================           |
    3858.849     1290     993.9       61    SwPowerCap   |=====================           |
    3909.590     1290     994.1       61    SwPowerCap   |=====================           |
    3960.886     1290     994.1       61    SwPowerCap   |=====================           |
Average Runtime: 201.17 us
Average Throughput: 1366.4 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 4068.749 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4025 J (avg 989.3 W over window)
SM Clock: avg 1308.0 MHz sd 130.5 MHz min 1237 MHz max 1965 MHz
Power: avg 890.9 W min 220.343 W max 1015.09 W
Temp: avg 52.1 C min 36 C max 56 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.214     1965     220.3       36          none   |================================|
      60.222     1965     236.5       36          none   |================================|
     111.075     1965     236.5       36          none   |================================|
     161.202     1237     335.6       47          none   |====================            |
     212.059     1237     335.6       47          none   |====================            |
     262.286     1327     417.4       47    SwPowerCap   |======================          |
     313.153     1327     417.4       47    SwPowerCap   |======================          |
     363.430     1312     501.6       48    SwPowerCap   |=====================           |
     414.352     1312     501.6       48    SwPowerCap   |=====================           |
     464.471     1312     588.8       50    SwPowerCap   |=====================           |
     515.394     1312     588.8       50    SwPowerCap   |=====================           |
     565.552     1237     662.5       50    SwPowerCap   |====================            |
     616.404     1237     662.5       50    SwPowerCap   |====================            |
     667.489     1275     735.7       50    SwPowerCap   |=====================           |
     718.383     1282     735.7       50    SwPowerCap   |=====================           |
     769.328     1282     808.0       51    SwPowerCap   |=====================           |
     820.299     1282     881.6       51    SwPowerCap   |=====================           |
     871.316     1282     881.6       51    SwPowerCap   |=====================           |
     922.294     1282     956.0       52    SwPowerCap   |=====================           |
     973.283     1282     956.0       52    SwPowerCap   |=====================           |
    1024.182     1282    1015.1       52    SwPowerCap   |=====================           |
    1075.281     1282    1015.1       52    SwPowerCap   |=====================           |
    1126.279     1282    1001.9       52    SwPowerCap   |=====================           |
    1177.286     1282    1001.9       52    SwPowerCap   |=====================           |
    1228.289     1282     999.6       52    SwPowerCap   |=====================           |
    1279.323     1282     999.6       52    SwPowerCap   |=====================           |
    1330.339     1282     995.7       53    SwPowerCap   |=====================           |
    1381.395     1282     995.7       53    SwPowerCap   |=====================           |
    1432.391     1282     990.5       53    SwPowerCap   |=====================           |
    1483.403     1282     990.5       53    SwPowerCap   |=====================           |
    1534.374     1282     988.0       53    SwPowerCap   |=====================           |
    1585.290     1282     988.0       53    SwPowerCap   |=====================           |
    1636.222     1282     991.2       53    SwPowerCap   |=====================           |
    1687.180     1282     991.2       53    SwPowerCap   |=====================           |
    1738.109     1282     991.4       53    SwPowerCap   |=====================           |
    1789.036     1282     991.4       53    SwPowerCap   |=====================           |
    1840.032     1282     991.6       53    SwPowerCap   |=====================           |
    1891.046     1282     991.6       53    SwPowerCap   |=====================           |
    1942.127     1282     991.4       53    SwPowerCap   |=====================           |
    1993.198     1282     991.4       53    SwPowerCap   |=====================           |
    2044.039     1282     991.2       53    SwPowerCap   |=====================           |
    2094.198     1282     991.2       53    SwPowerCap   |=====================           |
    2145.244     1282     991.1       53    SwPowerCap   |=====================           |
    2196.299     1282     991.1       53    SwPowerCap   |=====================           |
    2247.291     1282     991.2       53    SwPowerCap   |=====================           |
    2298.355     1282     991.2       53    SwPowerCap   |=====================           |
    2349.334     1282     991.2       53    SwPowerCap   |=====================           |
    2400.227     1282     991.2       53    SwPowerCap   |=====================           |
    2451.155     1282     991.5       53    SwPowerCap   |=====================           |
    2502.100     1282     991.5       53    SwPowerCap   |=====================           |
    2553.097     1282     991.8       53    SwPowerCap   |=====================           |
    2603.868     1282     991.8       53    SwPowerCap   |=====================           |
    2653.940     1282     991.9       53    SwPowerCap   |=====================           |
    2704.708     1282     991.9       53    SwPowerCap   |=====================           |
    2754.852     1282     992.1       54    SwPowerCap   |=====================           |
    2805.742     1282     992.1       54    SwPowerCap   |=====================           |
    2855.868     1282     992.3       54    SwPowerCap   |=====================           |
    2906.837     1282     992.3       54    SwPowerCap   |=====================           |
    2957.089     1282     992.6       54    SwPowerCap   |=====================           |
    3007.439     1282     992.6       54    SwPowerCap   |=====================           |
    3057.527     1282     992.8       54    SwPowerCap   |=====================           |
    3108.398     1282     992.8       54    SwPowerCap   |=====================           |
    3159.526     1282     993.0       54    SwPowerCap   |=====================           |
    3210.392     1282     993.0       54    SwPowerCap   |=====================           |
    3260.528     1282     993.1       54    SwPowerCap   |=====================           |
    3311.346     1282     993.1       54    SwPowerCap   |=====================           |
    3361.538     1282     993.3       55    SwPowerCap   |=====================           |
    3412.317     1282     993.3       55    SwPowerCap   |=====================           |
    3462.487     1282     993.7       55    SwPowerCap   |=====================           |
    3513.222     1282     993.7       55    SwPowerCap   |=====================           |
    3563.406     1275     992.9       55    SwPowerCap   |=====================           |
    3614.197     1275     992.9       55    SwPowerCap   |=====================           |
    3664.346     1297     992.9       55    SwPowerCap   |=====================           |
    3715.223     1297     992.9       55    SwPowerCap   |=====================           |
    3765.449     1275     992.4       55    SwPowerCap   |=====================           |
    3816.368     1275     992.4       55    SwPowerCap   |=====================           |
    3866.627     1275     993.5       56    SwPowerCap   |=====================           |
    3917.505     1275     993.5       56    SwPowerCap   |=====================           |
    3967.765     1290     993.9       56    SwPowerCap   |=====================           |
    4018.089     1290     993.9       56    SwPowerCap   |=====================           |
Average Runtime: 201.488 us
Average Throughput: 1364.24 TFLOP/s
```

```
Shape: 8192 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 4077.835 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4046 J (avg 992.3 W over window)
SM Clock: avg 1216.1 MHz sd 152.2 MHz min 1140 MHz max 1965 MHz
Power: avg 893.0 W min 237.623 W max 1013.88 W
Temp: avg 51.1 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.607     1965     237.6       35          none   |================================|
      53.193     1965     255.1       35          none   |================================|
     104.299     1965     255.1       35          none   |================================|
     155.314     1372     345.9       44    SwPowerCap   |======================          |
     206.351     1372     345.9       44    SwPowerCap   |======================          |
     257.479     1237     425.5       46    SwPowerCap   |====================            |
     308.594     1237     425.5       46    SwPowerCap   |====================            |
     358.725     1245     504.6       47    SwPowerCap   |====================            |
     409.860     1245     504.6       47    SwPowerCap   |====================            |
     459.942     1237     584.2       49    SwPowerCap   |====================            |
     510.050     1237     584.2       49    SwPowerCap   |====================            |
     561.073     1185     659.5       49    SwPowerCap   |===================             |
     612.170     1170     659.5       49    SwPowerCap   |===================             |
     663.125     1170     731.2       49    SwPowerCap   |===================             |
     714.131     1140     789.1       49    SwPowerCap   |===================             |
     765.211     1140     789.1       50    SwPowerCap   |===================             |
     816.160     1200     864.3       50    SwPowerCap   |====================            |
     867.308     1200     864.3       50    SwPowerCap   |====================            |
     917.530     1170     953.2       51    SwPowerCap   |===================             |
     968.632     1170     953.2       51    SwPowerCap   |===================             |
    1019.700     1200    1013.9       51    SwPowerCap   |====================            |
    1069.837     1200    1013.9       51    SwPowerCap   |====================            |
    1120.955     1170    1007.4       51    SwPowerCap   |===================             |
    1171.960     1170    1007.4       51    SwPowerCap   |===================             |
    1223.030     1155     999.4       51    SwPowerCap   |===================             |
    1274.101     1155     999.4       51    SwPowerCap   |===================             |
    1325.121     1177     993.4       51    SwPowerCap   |===================             |
    1376.129     1177     993.4       51    SwPowerCap   |===================             |
    1427.132     1177     990.0       52    SwPowerCap   |===================             |
    1478.186     1177     990.0       52    SwPowerCap   |===================             |
    1529.196     1192     989.2       52    SwPowerCap   |===================             |
    1580.337     1192     989.2       52    SwPowerCap   |===================             |
    1631.365     1185     991.1       52    SwPowerCap   |===================             |
    1682.502     1185     991.1       52    SwPowerCap   |===================             |
    1733.619     1170     994.0       52    SwPowerCap   |===================             |
    1783.754     1170     994.0       52    SwPowerCap   |===================             |
    1834.773     1185     992.3       52    SwPowerCap   |===================             |
    1885.796     1185     992.3       52    SwPowerCap   |===================             |
    1936.813     1177     992.7       52    SwPowerCap   |===================             |
    1987.787     1177     992.7       52    SwPowerCap   |===================             |
    2038.429     1162     993.5       53    SwPowerCap   |===================             |
    2089.417     1162     993.5       53    SwPowerCap   |===================             |
    2140.334     1192     992.8       52    SwPowerCap   |===================             |
    2191.482     1192     992.8       52    SwPowerCap   |===================             |
    2242.502     1177     993.9       53    SwPowerCap   |===================             |
    2293.604     1177     993.9       53    SwPowerCap   |===================             |
    2344.602     1170     994.6       53    SwPowerCap   |===================             |
    2395.652     1170     994.6       53    SwPowerCap   |===================             |
    2446.733     1185     995.1       53    SwPowerCap   |===================             |
    2497.771     1185     995.1       53    SwPowerCap   |===================             |
    2548.714     1140     995.1       53    SwPowerCap   |===================             |
    2599.658     1140     995.1       53    SwPowerCap   |===================             |
    2650.559     1177     994.9       53    SwPowerCap   |===================             |
    2701.462     1177     994.9       53    SwPowerCap   |===================             |
    2752.349     1192     994.0       53    SwPowerCap   |===================             |
    2803.225     1192     994.0       53    SwPowerCap   |===================             |
    2854.111     1177     995.3       53    SwPowerCap   |===================             |
    2904.947     1177     995.3       53    SwPowerCap   |===================             |
    2955.898     1170     995.9       53    SwPowerCap   |===================             |
    3006.640     1170     995.9       53    SwPowerCap   |===================             |
    3057.621     1192     994.4       53    SwPowerCap   |===================             |
    3108.581     1192     994.4       53    SwPowerCap   |===================             |
    3159.689     1185     994.7       53    SwPowerCap   |===================             |
    3210.681     1185     994.7       53    SwPowerCap   |===================             |
    3261.785     1170     994.2       54    SwPowerCap   |===================             |
    3312.857     1170     994.2       54    SwPowerCap   |===================             |
    3364.002     1200     994.2       53    SwPowerCap   |====================            |
    3414.927     1170     994.7       53    SwPowerCap   |===================             |
    3465.934     1170     994.7       54    SwPowerCap   |===================             |
    3516.878     1177     993.6       53    SwPowerCap   |===================             |
    3567.799     1177     993.6       53    SwPowerCap   |===================             |
    3618.705     1192     994.4       54    SwPowerCap   |===================             |
    3669.612     1192     994.4       54    SwPowerCap   |===================             |
    3720.573     1177     995.1       54    SwPowerCap   |===================             |
    3771.542     1177     995.1       54    SwPowerCap   |===================             |
    3822.614     1170     995.3       54    SwPowerCap   |===================             |
    3873.611     1170     995.3       54    SwPowerCap   |===================             |
    3924.636     1177     994.6       54    SwPowerCap   |===================             |
    3975.709     1177     994.6       54    SwPowerCap   |===================             |
    4026.830     1185     994.8       54    SwPowerCap   |===================             |
Average Runtime: 202.739 us
Average Throughput: 1355.82 TFLOP/s
```

</details>

### 16384x4096x4096

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3996.051 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3979 J (avg 996.0 W over window)
SM Clock: avg 1304.1 MHz sd 133.2 MHz min 1245 MHz max 1965 MHz
Power: avg 892.2 W min 253.67 W max 1019.5 W
Temp: avg 53.3 C min 38 C max 56 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.245     1965     253.7       38          none   |================================|
      82.522     1965     283.0       38          none   |================================|
     133.537     1965     283.0       38          none   |================================|
     184.324     1282     370.9       47    SwPowerCap   |=====================           |
     235.256     1282     370.9       47    SwPowerCap   |=====================           |
     286.014     1320     446.8       48    SwPowerCap   |=====================           |
     337.070     1320     446.8       48    SwPowerCap   |=====================           |
     387.876     1320     525.6       50    SwPowerCap   |=====================           |
     438.853     1320     525.6       50    SwPowerCap   |=====================           |
     489.612     1297     605.0       51    SwPowerCap   |=====================           |
     539.771     1297     605.0       51    SwPowerCap   |=====================           |
     590.653     1245     675.0       52    SwPowerCap   |====================            |
     640.777     1245     675.0       52    SwPowerCap   |====================            |
     691.570     1260     747.0       51    SwPowerCap   |=====================           |
     741.922     1260     747.0       51    SwPowerCap   |=====================           |
     792.705     1252     819.9       52    SwPowerCap   |====================            |
     843.325     1252     819.9       52    SwPowerCap   |====================            |
     894.174     1297     894.6       53    SwPowerCap   |=====================           |
     944.999     1290     894.6       53    SwPowerCap   |=====================           |
     995.137     1290     969.2       53    SwPowerCap   |=====================           |
    1045.743     1260    1019.5       53    SwPowerCap   |=====================           |
    1096.570     1260    1019.5       53    SwPowerCap   |=====================           |
    1147.644     1260    1002.8       53    SwPowerCap   |=====================           |
    1198.406     1260    1002.8       53    SwPowerCap   |=====================           |
    1248.644     1260     999.1       54    SwPowerCap   |=====================           |
    1299.338     1260     999.1       54    SwPowerCap   |=====================           |
    1349.485     1275     992.4       54    SwPowerCap   |=====================           |
    1400.190     1275     992.4       54    SwPowerCap   |=====================           |
    1450.413     1282     986.9       54    SwPowerCap   |=====================           |
    1501.314     1282     986.9       54    SwPowerCap   |=====================           |
    1551.495     1290     987.9       54    SwPowerCap   |=====================           |
    1602.395     1290     987.9       54    SwPowerCap   |=====================           |
    1652.583     1275     989.2       54    SwPowerCap   |=====================           |
    1703.672     1275     989.2       54    SwPowerCap   |=====================           |
    1754.985     1290     990.8       54    SwPowerCap   |=====================           |
    1805.830     1290     990.8       54    SwPowerCap   |=====================           |
    1856.953     1282     991.7       54    SwPowerCap   |=====================           |
    1907.787     1282     991.7       54    SwPowerCap   |=====================           |
    1958.838     1290     990.7       55    SwPowerCap   |=====================           |
    2009.690     1290     990.7       55    SwPowerCap   |=====================           |
    2060.707     1275     989.3       55    SwPowerCap   |=====================           |
    2111.587     1275     989.3       55    SwPowerCap   |=====================           |
    2162.666     1275     989.8       55    SwPowerCap   |=====================           |
    2213.619     1275     989.8       55    SwPowerCap   |=====================           |
    2263.828     1275     990.0       55    SwPowerCap   |=====================           |
    2314.829     1275     990.0       55    SwPowerCap   |=====================           |
    2365.904     1290     992.3       55    SwPowerCap   |=====================           |
    2415.986     1290     992.3       55    SwPowerCap   |=====================           |
    2467.074     1290     995.1       55    SwPowerCap   |=====================           |
    2518.029     1290     995.1       55    SwPowerCap   |=====================           |
    2568.129     1275     996.4       55    SwPowerCap   |=====================           |
    2619.099     1275     996.4       55    SwPowerCap   |=====================           |
    2670.063     1275     995.3       55    SwPowerCap   |=====================           |
    2721.000     1275     995.3       55    SwPowerCap   |=====================           |
    2772.005     1260     994.7       55    SwPowerCap   |=====================           |
    2823.101     1260     994.7       55    SwPowerCap   |=====================           |
    2874.060     1290     995.2       55    SwPowerCap   |=====================           |
    2925.153     1290     995.2       55    SwPowerCap   |=====================           |
    2976.117     1275     993.5       55    SwPowerCap   |=====================           |
    3026.787     1275     993.5       55    SwPowerCap   |=====================           |
    3077.840     1260     994.3       55    SwPowerCap   |=====================           |
    3128.845     1260     994.3       55    SwPowerCap   |=====================           |
    3179.887     1290     994.3       55    SwPowerCap   |=====================           |
    3230.890     1290     994.3       55    SwPowerCap   |=====================           |
    3281.953     1260     992.9       55    SwPowerCap   |=====================           |
    3332.914     1260     992.9       55    SwPowerCap   |=====================           |
    3383.893     1275     991.9       56    SwPowerCap   |=====================           |
    3434.823     1275     991.9       56    SwPowerCap   |=====================           |
    3485.782     1260     991.1       56    SwPowerCap   |=====================           |
    3536.824     1260     991.1       56    SwPowerCap   |=====================           |
    3587.822     1290     990.9       56    SwPowerCap   |=====================           |
    3638.886     1290     990.9       56    SwPowerCap   |=====================           |
    3689.825     1275     993.1       56    SwPowerCap   |=====================           |
    3740.884     1275     993.1       56    SwPowerCap   |=====================           |
    3791.881     1282     993.7       56    SwPowerCap   |=====================           |
    3842.817     1282     993.7       56    SwPowerCap   |=====================           |
    3893.840     1260     992.2       56    SwPowerCap   |=====================           |
    3944.938     1260     992.2       56    SwPowerCap   |=====================           |
Average Runtime: 399.743 us
Average Throughput: 1375.27 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 4070.121 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4026 J (avg 989.3 W over window)
SM Clock: avg 1204.2 MHz sd 152.2 MHz min 1140 MHz max 1965 MHz
Power: avg 896.8 W min 219.8 W max 1012.7 W
Temp: avg 45.8 C min 30 C max 49 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.286     1965     219.8       30          none   |================================|
      71.463     1965     280.6       30          none   |================================|
     121.552     1965     280.6       30          none   |================================|
     172.321     1177     368.3       39    SwPowerCap   |===================             |
     222.505     1177     368.3       39    SwPowerCap   |===================             |
     273.275     1245     451.5       41    SwPowerCap   |====================            |
     323.443     1245     451.5       41    SwPowerCap   |====================            |
     374.268     1252     535.8       43    SwPowerCap   |====================            |
     424.568     1252     535.8       43    SwPowerCap   |====================            |
     475.485     1237     618.6       44    SwPowerCap   |====================            |
     525.695     1237     618.6       44    SwPowerCap   |====================            |
     576.551     1140     689.2       44    SwPowerCap   |===================             |
     626.792     1140     689.2       44    SwPowerCap   |===================             |
     677.699     1170     763.2       44    SwPowerCap   |===================             |
     727.867     1170     763.2       44    SwPowerCap   |===================             |
     778.741     1155     837.0       45    SwPowerCap   |===================             |
     828.836     1155     837.0       45    SwPowerCap   |===================             |
     879.678     1170     911.9       45    SwPowerCap   |===================             |
     929.787     1170     911.9       45    SwPowerCap   |===================             |
     980.637     1170     985.6       45    SwPowerCap   |===================             |
    1031.511     1170     985.6       45    SwPowerCap   |===================             |
    1082.368     1147    1012.7       46    SwPowerCap   |===================             |
    1132.427     1147    1012.7       46    SwPowerCap   |===================             |
    1183.207     1147     999.6       46    SwPowerCap   |===================             |
    1233.435     1147     999.6       46    SwPowerCap   |===================             |
    1284.214     1147    1001.0       46    SwPowerCap   |===================             |
    1334.304     1147    1001.0       46    SwPowerCap   |===================             |
    1385.154     1185     995.3       46    SwPowerCap   |===================             |
    1435.341     1185     995.3       46    SwPowerCap   |===================             |
    1486.216     1200     992.0       46    SwPowerCap   |====================            |
    1536.470     1200     992.0       46    SwPowerCap   |====================            |
    1587.371     1155     994.5       47    SwPowerCap   |===================             |
    1637.596     1155     994.5       47    SwPowerCap   |===================             |
    1688.572     1170     996.4       47    SwPowerCap   |===================             |
    1738.821     1170     996.4       47    SwPowerCap   |===================             |
    1789.767     1185     996.4       47    SwPowerCap   |===================             |
    1840.067     1185     996.4       47    SwPowerCap   |===================             |
    1890.959     1170     995.9       47    SwPowerCap   |===================             |
    1941.115     1170     995.9       47    SwPowerCap   |===================             |
    1991.948     1147     997.0       47    SwPowerCap   |===================             |
    2042.027     1147     997.0       47    SwPowerCap   |===================             |
    2092.874     1177     994.7       47    SwPowerCap   |===================             |
    2143.918     1177     994.7       47    SwPowerCap   |===================             |
    2194.717     1147     994.6       47    SwPowerCap   |===================             |
    2245.744     1147     994.6       47    SwPowerCap   |===================             |
    2296.512     1170     991.0       47    SwPowerCap   |===================             |
    2347.538     1170     991.0       47    SwPowerCap   |===================             |
    2398.309     1147     992.3       47    SwPowerCap   |===================             |
    2449.394     1147     992.3       47    SwPowerCap   |===================             |
    2500.220     1185     991.8       47    SwPowerCap   |===================             |
    2551.347     1185     991.8       47    SwPowerCap   |===================             |
    2602.183     1170     989.7       47    SwPowerCap   |===================             |
    2652.227     1170     989.7       47    SwPowerCap   |===================             |
    2703.017     1170     990.2       47    SwPowerCap   |===================             |
    2753.197     1170     990.2       47    SwPowerCap   |===================             |
    2803.954     1170     991.0       48    SwPowerCap   |===================             |
    2854.152     1170     991.0       48    SwPowerCap   |===================             |
    2904.970     1192     992.3       48    SwPowerCap   |===================             |
    2955.162     1192     992.3       48    SwPowerCap   |===================             |
    3006.019     1185     992.3       48    SwPowerCap   |===================             |
    3056.271     1185     992.3       48    SwPowerCap   |===================             |
    3107.071     1170     991.9       48    SwPowerCap   |===================             |
    3157.271     1177     991.9       48    SwPowerCap   |===================             |
    3208.129     1177     991.2       48    SwPowerCap   |===================             |
    3258.221     1170     991.2       48    SwPowerCap   |===================             |
    3309.145     1170     991.8       48    SwPowerCap   |===================             |
    3359.322     1170     991.8       48    SwPowerCap   |===================             |
    3410.245     1170     991.8       48    SwPowerCap   |===================             |
    3460.354     1155     992.1       48    SwPowerCap   |===================             |
    3511.193     1155     992.1       48    SwPowerCap   |===================             |
    3562.322     1170     991.6       48    SwPowerCap   |===================             |
    3613.137     1170     991.6       48    SwPowerCap   |===================             |
    3663.201     1170     991.8       48    SwPowerCap   |===================             |
    3713.951     1170     991.8       48    SwPowerCap   |===================             |
    3765.035     1200     991.5       48    SwPowerCap   |====================            |
    3815.820     1200     991.5       48    SwPowerCap   |====================            |
    3866.883     1170     991.2       48    SwPowerCap   |===================             |
    3917.674     1170     991.2       48    SwPowerCap   |===================             |
    3968.700     1170     991.5       49    SwPowerCap   |===================             |
    4019.034     1170     991.5       49    SwPowerCap   |===================             |
Average Runtime: 404.477 us
Average Throughput: 1359.18 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3908.271 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3858 J (avg 987.2 W over window)
SM Clock: avg 1340.4 MHz sd 132.1 MHz min 1282 MHz max 1965 MHz
Power: avg 888.0 W min 223.47 W max 1021.05 W
Temp: avg 46.5 C min 31 C max 49 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.865     1965     223.5       31          none   |================================|
      56.127     1965     245.9       32          none   |================================|
     106.419     1965     245.9       32          none   |================================|
     157.600     1545     353.0       41          none   |=========================       |
     207.964     1545     353.0       41          none   |=========================       |
     258.280     1297     429.3       42    SwPowerCap   |=====================           |
     308.542     1297     429.3       42    SwPowerCap   |=====================           |
     358.796     1372     511.2       44    SwPowerCap   |======================          |
     409.949     1372     511.2       44    SwPowerCap   |======================          |
     460.108     1335     591.9       44    SwPowerCap   |======================          |
     511.189     1335     591.9       44    SwPowerCap   |======================          |
     561.549     1282     663.6       44    SwPowerCap   |=====================           |
     612.627     1282     663.6       44    SwPowerCap   |=====================           |
     663.744     1312     736.6       45    SwPowerCap   |=====================           |
     714.172     1312     736.6       45    SwPowerCap   |=====================           |
     765.334     1305     811.6       46    SwPowerCap   |=====================           |
     815.618     1305     811.6       46    SwPowerCap   |=====================           |
     865.968     1312     885.7       46    SwPowerCap   |=====================           |
     916.267     1312     885.7       46    SwPowerCap   |=====================           |
     966.604     1335     960.5       46    SwPowerCap   |======================          |
    1017.278     1335     960.5       46    SwPowerCap   |======================          |
    1067.535     1320    1021.0       47    SwPowerCap   |=====================           |
    1117.761     1320    1021.0       47    SwPowerCap   |=====================           |
    1168.843     1312     997.9       47    SwPowerCap   |=====================           |
    1219.115     1312     997.9       47    SwPowerCap   |=====================           |
    1270.221     1290     999.9       47    SwPowerCap   |=====================           |
    1320.365     1290     999.9       47    SwPowerCap   |=====================           |
    1371.541     1305     995.4       47    SwPowerCap   |=====================           |
    1421.691     1305     995.4       47    SwPowerCap   |=====================           |
    1471.988     1305     989.0       47    SwPowerCap   |=====================           |
    1523.132     1305     989.0       47    SwPowerCap   |=====================           |
    1573.513     1290     991.1       47    SwPowerCap   |=====================           |
    1624.622     1290     991.1       47    SwPowerCap   |=====================           |
    1674.819     1312     995.1       47    SwPowerCap   |=====================           |
    1725.968     1312     995.1       47    SwPowerCap   |=====================           |
    1776.281     1305     995.9       47    SwPowerCap   |=====================           |
    1827.222     1305     995.9       47    SwPowerCap   |=====================           |
    1877.648     1312     997.2       48    SwPowerCap   |=====================           |
    1928.693     1305     997.2       48    SwPowerCap   |=====================           |
    1979.092     1305     998.0       48    SwPowerCap   |=====================           |
    2029.938     1312     998.0       48    SwPowerCap   |=====================           |
    2080.136     1312     997.4       48    SwPowerCap   |=====================           |
    2131.041     1312     996.4       48    SwPowerCap   |=====================           |
    2181.311     1312     996.4       48    SwPowerCap   |=====================           |
    2232.238     1312     995.0       48    SwPowerCap   |=====================           |
    2282.752     1312     995.0       48    SwPowerCap   |=====================           |
    2333.707     1290     995.5       48    SwPowerCap   |=====================           |
    2384.231     1290     995.5       48    SwPowerCap   |=====================           |
    2435.260     1312     995.8       48    SwPowerCap   |=====================           |
    2485.874     1312     995.8       48    SwPowerCap   |=====================           |
    2537.003     1312     995.6       48    SwPowerCap   |=====================           |
    2587.684     1312     995.6       48    SwPowerCap   |=====================           |
    2638.752     1312     995.2       48    SwPowerCap   |=====================           |
    2689.483     1312     995.2       48    SwPowerCap   |=====================           |
    2740.543     1305     994.2       48    SwPowerCap   |=====================           |
    2791.148     1305     994.2       48    SwPowerCap   |=====================           |
    2842.162     1290     994.6       49    SwPowerCap   |=====================           |
    2892.683     1290     994.6       49    SwPowerCap   |=====================           |
    2943.680     1312     994.7       49    SwPowerCap   |=====================           |
    2994.063     1312     994.7       49    SwPowerCap   |=====================           |
    3044.190     1305     993.7       48    SwPowerCap   |=====================           |
    3094.601     1305     993.7       48    SwPowerCap   |=====================           |
    3145.542     1290     994.1       49    SwPowerCap   |=====================           |
    3196.016     1290     994.1       49    SwPowerCap   |=====================           |
    3247.015     1305     994.0       49    SwPowerCap   |=====================           |
    3297.607     1305     994.0       49    SwPowerCap   |=====================           |
    3348.616     1312     994.2       49    SwPowerCap   |=====================           |
    3399.229     1312     994.2       49    SwPowerCap   |=====================           |
    3450.299     1305     993.7       49    SwPowerCap   |=====================           |
    3500.828     1305     993.7       49    SwPowerCap   |=====================           |
    3551.987     1305     994.5       49    SwPowerCap   |=====================           |
    3602.522     1305     994.5       49    SwPowerCap   |=====================           |
    3653.520     1305     993.9       49    SwPowerCap   |=====================           |
    3704.085     1305     993.9       49    SwPowerCap   |=====================           |
    3755.151     1312     995.0       49    SwPowerCap   |=====================           |
    3805.788     1312     995.0       49    SwPowerCap   |=====================           |
    3856.763     1312     994.0       49    SwPowerCap   |=====================           |
Average Runtime: 391.391 us
Average Throughput: 1404.62 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3852.678 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3849 J (avg 999.1 W over window)
SM Clock: avg 1336.1 MHz sd 129.8 MHz min 1215 MHz max 1965 MHz
Power: avg 888.4 W min 223.222 W max 1015.38 W
Temp: avg 57.4 C min 42 C max 60 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.191     1965     223.2       42          none   |================================|
      52.289     1965     223.2       42          none   |================================|
     103.188     1965     271.7       45          none   |================================|
     153.577     1252     365.0       45          none   |====================            |
     204.624     1252     365.0       53    SwPowerCap   |====================            |
     254.978     1215     447.2       54    SwPowerCap   |====================            |
     305.964     1215     447.2       54    SwPowerCap   |====================            |
     356.398     1237     527.4       56    SwPowerCap   |====================            |
     407.360     1237     527.4       56    SwPowerCap   |====================            |
     457.890     1327     604.7       56    SwPowerCap   |======================          |
     508.859     1327     604.7       56    SwPowerCap   |======================          |
     559.187     1327     680.5       57    SwPowerCap   |======================          |
     610.108     1327     680.5       57    SwPowerCap   |======================          |
     660.560     1290     753.3       57    SwPowerCap   |=====================           |
     711.508     1290     753.3       57    SwPowerCap   |=====================           |
     761.829     1305     825.0       57    SwPowerCap   |=====================           |
     812.637     1305     825.0       57    SwPowerCap   |=====================           |
     862.892     1327     899.0       57    SwPowerCap   |======================          |
     913.784     1327     899.0       57    SwPowerCap   |======================          |
     964.169     1327     973.6       58    SwPowerCap   |======================          |
    1015.161     1327     973.6       58    SwPowerCap   |======================          |
    1065.536     1320    1015.4       58    SwPowerCap   |=====================           |
    1116.467     1320    1015.4       58    SwPowerCap   |=====================           |
    1166.937     1305    1000.1       58    SwPowerCap   |=====================           |
    1217.985     1305    1000.1       58    SwPowerCap   |=====================           |
    1268.269     1320     995.2       58    SwPowerCap   |=====================           |
    1319.200     1320     995.2       58    SwPowerCap   |=====================           |
    1369.451     1305     989.6       58    SwPowerCap   |=====================           |
    1420.458     1305     989.6       58    SwPowerCap   |=====================           |
    1470.831     1305     990.1       58    SwPowerCap   |=====================           |
    1521.769     1305     990.1       58    SwPowerCap   |=====================           |
    1572.022     1305     989.3       58    SwPowerCap   |=====================           |
    1623.039     1305     989.3       58    SwPowerCap   |=====================           |
    1673.191     1320     992.1       58    SwPowerCap   |=====================           |
    1724.149     1320     992.1       58    SwPowerCap   |=====================           |
    1775.232     1327     992.4       58    SwPowerCap   |======================          |
    1826.260     1327     992.4       58    SwPowerCap   |======================          |
    1877.241     1320     993.1       59    SwPowerCap   |=====================           |
    1928.324     1320     993.1       59    SwPowerCap   |=====================           |
    1979.279     1305     992.3       59    SwPowerCap   |=====================           |
    2030.055     1305     992.3       59    SwPowerCap   |=====================           |
    2080.128     1320     992.2       59    SwPowerCap   |=====================           |
    2131.213     1320     992.2       59    SwPowerCap   |=====================           |
    2182.306     1320     990.8       59    SwPowerCap   |=====================           |
    2233.456     1320     990.8       59    SwPowerCap   |=====================           |
    2283.537     1327     992.6       59    SwPowerCap   |======================          |
    2333.686     1327     992.6       59    SwPowerCap   |======================          |
    2383.809     1320     993.4       59    SwPowerCap   |=====================           |
    2433.890     1320     993.4       59    SwPowerCap   |=====================           |
    2484.951     1320     993.0       59    SwPowerCap   |=====================           |
    2535.192     1320     993.0       59    SwPowerCap   |=====================           |
    2585.327     1320     992.5       59    SwPowerCap   |=====================           |
    2635.595     1320     992.5       59    SwPowerCap   |=====================           |
    2685.730     1320     993.3       59    SwPowerCap   |=====================           |
    2735.978     1320     993.3       59    SwPowerCap   |=====================           |
    2786.962     1305     993.6       59    SwPowerCap   |=====================           |
    2837.993     1305     993.6       59    SwPowerCap   |=====================           |
    2888.891     1305     993.0       59    SwPowerCap   |=====================           |
    2940.011     1305     993.0       59    SwPowerCap   |=====================           |
    2991.114     1327     992.3       59    SwPowerCap   |======================          |
    3041.620     1327     992.3       59    SwPowerCap   |======================          |
    3092.482     1320     993.1       59    SwPowerCap   |=====================           |
    3143.544     1320     993.1       59    SwPowerCap   |=====================           |
    3194.302     1305     994.0       59    SwPowerCap   |=====================           |
    3244.497     1305     994.0       59    SwPowerCap   |=====================           |
    3295.340     1327     993.1       59    SwPowerCap   |======================          |
    3345.500     1327     993.1       59    SwPowerCap   |======================          |
    3396.331     1327     992.2       59    SwPowerCap   |======================          |
    3446.540     1327     992.2       59    SwPowerCap   |======================          |
    3497.539     1327     992.8       59    SwPowerCap   |======================          |
    3547.919     1327     992.8       59    SwPowerCap   |======================          |
    3598.924     1327     993.2       59    SwPowerCap   |======================          |
    3649.260     1327     993.2       59    SwPowerCap   |======================          |
    3700.149     1305     993.3       60    SwPowerCap   |=====================           |
    3750.285     1305     993.3       60    SwPowerCap   |=====================           |
    3801.174     1327     993.0       60    SwPowerCap   |======================          |
Average Runtime: 385.134 us
Average Throughput: 1427.44 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3976.133 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3893 J (avg 979.1 W over window)
SM Clock: avg 1314.1 MHz sd 107.3 MHz min 1267 MHz max 1965 MHz
Power: avg 893.1 W min 248.343 W max 1017.13 W
Temp: avg 51.2 C min 34 C max 55 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.846     1965     248.3       34          none   |================================|
      60.937     1965     249.6       34          none   |================================|
     111.397     1357     249.6       34          none   |======================          |
     162.844     1357     337.0       44          none   |======================          |
     213.456     1305     414.2       46          none   |=====================           |
     263.945     1305     414.2       46    SwPowerCap   |=====================           |
     315.001     1357     494.0       47    SwPowerCap   |======================          |
     365.393     1357     494.0       47    SwPowerCap   |======================          |
     416.392     1335     571.1       48    SwPowerCap   |======================          |
     467.520     1335     571.1       48    SwPowerCap   |======================          |
     518.158     1335     649.0       48    SwPowerCap   |======================          |
     569.029     1335     649.0       48    SwPowerCap   |======================          |
     619.393     1267     718.2       49    SwPowerCap   |=====================           |
     670.372     1267     718.2       49    SwPowerCap   |=====================           |
     721.359     1290     791.9       49    SwPowerCap   |=====================           |
     772.688     1290     791.9       49    SwPowerCap   |=====================           |
     823.398     1297     866.3       50    SwPowerCap   |=====================           |
     873.977     1297     866.3       50    SwPowerCap   |=====================           |
     925.039     1297     941.4       50    SwPowerCap   |=====================           |
     975.942     1297     941.4       50    SwPowerCap   |=====================           |
    1026.666     1297    1017.1       50    SwPowerCap   |=====================           |
    1076.923     1297    1017.1       50    SwPowerCap   |=====================           |
    1127.884     1297    1004.2       51    SwPowerCap   |=====================           |
    1178.611     1297    1004.2       51    SwPowerCap   |=====================           |
    1228.849     1290    1001.5       51    SwPowerCap   |=====================           |
    1279.310     1290    1001.5       51    SwPowerCap   |=====================           |
    1330.250     1297     996.9       51    SwPowerCap   |=====================           |
    1381.492     1297     996.9       51    SwPowerCap   |=====================           |
    1432.577     1282     992.1       52    SwPowerCap   |=====================           |
    1482.975     1282     992.1       52    SwPowerCap   |=====================           |
    1534.153     1297     990.8       52    SwPowerCap   |=====================           |
    1584.511     1297     990.8       52    SwPowerCap   |=====================           |
    1635.412     1297     993.3       52    SwPowerCap   |=====================           |
    1686.733     1297     993.3       52    SwPowerCap   |=====================           |
    1737.583     1305     993.5       52    SwPowerCap   |=====================           |
    1788.689     1305     993.5       52    SwPowerCap   |=====================           |
    1840.032     1282     993.3       53    SwPowerCap   |=====================           |
    1890.571     1282     993.3       53    SwPowerCap   |=====================           |
    1941.495     1282     992.0       53    SwPowerCap   |=====================           |
    1992.929     1282     992.0       53    SwPowerCap   |=====================           |
    2043.236     1297     991.8       53    SwPowerCap   |=====================           |
    2094.261     1297     991.8       53    SwPowerCap   |=====================           |
    2144.668     1282     991.4       53    SwPowerCap   |=====================           |
    2195.344     1282     991.4       53    SwPowerCap   |=====================           |
    2246.195     1297     991.9       53    SwPowerCap   |=====================           |
    2296.921     1297     991.9       53    SwPowerCap   |=====================           |
    2347.773     1282     991.1       53    SwPowerCap   |=====================           |
    2398.571     1282     991.1       53    SwPowerCap   |=====================           |
    2449.184     1297     991.9       53    SwPowerCap   |=====================           |
    2500.219     1297     991.9       53    SwPowerCap   |=====================           |
    2550.875     1282     992.5       53    SwPowerCap   |=====================           |
    2601.511     1282     992.5       53    SwPowerCap   |=====================           |
    2652.469     1282     992.6       53    SwPowerCap   |=====================           |
    2703.434     1282     992.6       53    SwPowerCap   |=====================           |
    2753.965     1297     992.7       54    SwPowerCap   |=====================           |
    2805.124     1297     992.7       54    SwPowerCap   |=====================           |
    2856.105     1290     993.1       54    SwPowerCap   |=====================           |
    2906.593     1290     993.1       54    SwPowerCap   |=====================           |
    2957.586     1282     993.8       54    SwPowerCap   |=====================           |
    3008.883     1282     993.8       54    SwPowerCap   |=====================           |
    3059.951     1297     994.4       54    SwPowerCap   |=====================           |
    3111.301     1297     994.4       54    SwPowerCap   |=====================           |
    3162.321     1282     994.1       54    SwPowerCap   |=====================           |
    3213.179     1282     994.1       54    SwPowerCap   |=====================           |
    3263.707     1290     993.0       54    SwPowerCap   |=====================           |
    3314.712     1305     993.0       54    SwPowerCap   |=====================           |
    3365.677     1305     992.7       54    SwPowerCap   |=====================           |
    3415.945     1290     993.4       54    SwPowerCap   |=====================           |
    3466.952     1290     993.4       54    SwPowerCap   |=====================           |
    3518.038     1282     993.4       54    SwPowerCap   |=====================           |
    3569.061     1282     993.4       54    SwPowerCap   |=====================           |
    3619.757     1290     993.6       54    SwPowerCap   |=====================           |
    3670.586     1290     993.6       54    SwPowerCap   |=====================           |
    3721.452     1305     994.1       55    SwPowerCap   |=====================           |
    3772.278     1305     994.1       55    SwPowerCap   |=====================           |
    3823.484     1282     994.5       55    SwPowerCap   |=====================           |
    3874.007     1282     994.5       55    SwPowerCap   |=====================           |
    3925.124     1305     993.6       55    SwPowerCap   |=====================           |
Average Runtime: 394.392 us
Average Throughput: 1393.93 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 4026.381 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3970 J (avg 986.1 W over window)
SM Clock: avg 1212.4 MHz sd 174.7 MHz min 1132 MHz max 1965 MHz
Power: avg 893.4 W min 250.743 W max 1010.37 W
Temp: avg 51.6 C min 36 C max 54 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.376     1965     250.7       36          none   |================================|
      62.233     1965     250.7       36          none   |================================|
     113.341     1965     316.0       43          none   |================================|
     164.532     1965     316.0       43          none   |================================|
     215.655     1207     399.0       46    SwPowerCap   |====================            |
     266.830     1207     399.0       46    SwPowerCap   |====================            |
     318.011     1207     474.7       48    SwPowerCap   |====================            |
     368.152     1207     474.7       48    SwPowerCap   |====================            |
     418.405     1207     556.6       49    SwPowerCap   |====================            |
     469.498     1207     556.6       49    SwPowerCap   |====================            |
     519.779     1215     634.3       50    SwPowerCap   |====================            |
     570.803     1215     634.3       50    SwPowerCap   |====================            |
     621.823     1132     702.2       50    SwPowerCap   |==================              |
     672.997     1132     702.2       50    SwPowerCap   |==================              |
     723.124     1147     776.8       50    SwPowerCap   |===================             |
     774.211     1147     776.8       50    SwPowerCap   |===================             |
     825.391     1147     848.3       51    SwPowerCap   |===================             |
     876.506     1162     921.6       51    SwPowerCap   |===================             |
     926.615     1162     921.6       51    SwPowerCap   |===================             |
     977.633     1170     994.7       51    SwPowerCap   |===================             |
    1028.753     1170     994.7       51    SwPowerCap   |===================             |
    1079.682     1192    1010.4       52    SwPowerCap   |===================             |
    1130.795     1192    1010.4       52    SwPowerCap   |===================             |
    1181.710     1147    1004.5       52    SwPowerCap   |===================             |
    1232.854     1147    1004.5       52    SwPowerCap   |===================             |
    1283.998     1170     998.5       52    SwPowerCap   |===================             |
    1334.970     1170     998.5       52    SwPowerCap   |===================             |
    1386.059     1155     991.0       52    SwPowerCap   |===================             |
    1437.093     1155     991.0       52    SwPowerCap   |===================             |
    1488.236     1200     985.6       53    SwPowerCap   |====================            |
    1539.263     1200     985.6       53    SwPowerCap   |====================            |
    1590.468     1170     989.6       52    SwPowerCap   |===================             |
    1641.534     1170     989.6       52    SwPowerCap   |===================             |
    1692.642     1177     991.5       52    SwPowerCap   |===================             |
    1742.833     1177     991.5       52    SwPowerCap   |===================             |
    1793.466     1170     992.1       53    SwPowerCap   |===================             |
    1843.613     1170     992.1       53    SwPowerCap   |===================             |
    1894.779     1162     993.1       53    SwPowerCap   |===================             |
    1945.946     1162     993.1       53    SwPowerCap   |===================             |
    1996.065     1177     993.8       53    SwPowerCap   |===================             |
    2046.305     1177     993.8       53    SwPowerCap   |===================             |
    2097.424     1155     991.7       53    SwPowerCap   |===================             |
    2147.567     1155     991.7       53    SwPowerCap   |===================             |
    2198.734     1170     992.7       53    SwPowerCap   |===================             |
    2249.814     1170     992.7       53    SwPowerCap   |===================             |
    2300.910     1162     993.2       53    SwPowerCap   |===================             |
    2352.000     1162     993.2       53    SwPowerCap   |===================             |
    2402.120     1162     993.4       53    SwPowerCap   |===================             |
    2453.195     1162     993.4       53    SwPowerCap   |===================             |
    2503.426     1185     995.1       53    SwPowerCap   |===================             |
    2553.569     1185     995.1       53    SwPowerCap   |===================             |
    2604.704     1162     995.3       53    SwPowerCap   |===================             |
    2655.802     1162     995.3       53    SwPowerCap   |===================             |
    2706.909     1170     995.3       53    SwPowerCap   |===================             |
    2757.861     1170     995.3       53    SwPowerCap   |===================             |
    2808.913     1170     994.2       53    SwPowerCap   |===================             |
    2859.779     1170     994.2       53    SwPowerCap   |===================             |
    2910.942     1155     994.3       53    SwPowerCap   |===================             |
    2961.818     1155     994.3       53    SwPowerCap   |===================             |
    3012.831     1185     994.3       53    SwPowerCap   |===================             |
    3063.620     1185     994.3       53    SwPowerCap   |===================             |
    3113.826     1155     993.8       54    SwPowerCap   |===================             |
    3164.700     1155     993.8       54    SwPowerCap   |===================             |
    3214.930     1177     995.1       54    SwPowerCap   |===================             |
    3265.684     1177     995.1       54    SwPowerCap   |===================             |
    3316.009     1170     995.3       54    SwPowerCap   |===================             |
    3366.861     1170     995.3       54    SwPowerCap   |===================             |
    3417.092     1177     994.8       54    SwPowerCap   |===================             |
    3467.978     1177     994.8       54    SwPowerCap   |===================             |
    3518.130     1170     993.0       54    SwPowerCap   |===================             |
    3568.947     1170     993.0       54    SwPowerCap   |===================             |
    3619.115     1170     994.0       54    SwPowerCap   |===================             |
    3670.050     1170     994.0       54    SwPowerCap   |===================             |
    3720.339     1177     994.5       54    SwPowerCap   |===================             |
    3771.318     1177     994.5       54    SwPowerCap   |===================             |
    3822.437     1177     995.7       54    SwPowerCap   |===================             |
    3873.376     1177     995.7       54    SwPowerCap   |===================             |
    3924.507     1170     994.0       54    SwPowerCap   |===================             |
    3975.540     1170     994.0       54    SwPowerCap   |===================             |
Average Runtime: 401.997 us
Average Throughput: 1367.56 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3956.759 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3879 J (avg 980.5 W over window)
SM Clock: avg 1267.1 MHz sd 119.6 MHz min 1170 MHz max 1965 MHz
Power: avg 889.7 W min 218.425 W max 1006.43 W
Temp: avg 45.9 C min 30 C max 49 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.258     1965     218.4       30          none   |================================|
      62.516     1965     218.4       30          none   |================================|
     113.391     1432     288.6       30          none   |=======================         |
     163.533     1432     288.6       30          none   |=======================         |
     214.348     1275     353.2       39    SwPowerCap   |=====================           |
     264.418     1275     353.2       39    SwPowerCap   |=====================           |
     315.159     1312     454.6       41    SwPowerCap   |=====================           |
     366.163     1312     454.6       41    SwPowerCap   |=====================           |
     416.941     1335     539.4       43    SwPowerCap   |======================          |
     468.021     1237     620.5       43    SwPowerCap   |====================            |
     518.781     1237     620.5       44    SwPowerCap   |====================            |
     568.963     1207     693.2       44    SwPowerCap   |====================            |
     619.712     1207     693.2       44    SwPowerCap   |====================            |
     669.955     1237     767.4       45    SwPowerCap   |====================            |
     720.633     1237     767.4       45    SwPowerCap   |====================            |
     770.822     1237     826.7       45    SwPowerCap   |====================            |
     821.552     1237     826.7       45    SwPowerCap   |====================            |
     871.813     1252     901.9       45    SwPowerCap   |====================            |
     922.649     1252     901.9       45    SwPowerCap   |====================            |
     972.884     1290     978.5       46    SwPowerCap   |=====================           |
    1023.337     1290     978.5       46    SwPowerCap   |=====================           |
    1073.499     1237    1006.4       46    SwPowerCap   |====================            |
    1124.308     1237    1006.4       46    SwPowerCap   |====================            |
    1174.406     1237    1002.5       46    SwPowerCap   |====================            |
    1225.357     1237    1002.5       46    SwPowerCap   |====================            |
    1275.393     1245     998.3       47    SwPowerCap   |====================            |
    1326.114     1245     998.3       47    SwPowerCap   |====================            |
    1376.220     1237     993.1       47    SwPowerCap   |====================            |
    1426.948     1237     993.1       47    SwPowerCap   |====================            |
    1477.137     1237     990.3       47    SwPowerCap   |====================            |
    1527.839     1237     990.3       47    SwPowerCap   |====================            |
    1578.068     1245     993.3       47    SwPowerCap   |====================            |
    1628.790     1245     993.3       47    SwPowerCap   |====================            |
    1678.875     1237     994.9       47    SwPowerCap   |====================            |
    1729.630     1237     994.9       47    SwPowerCap   |====================            |
    1779.935     1237     994.3       47    SwPowerCap   |====================            |
    1830.793     1237     994.3       47    SwPowerCap   |====================            |
    1881.021     1237     994.8       47    SwPowerCap   |====================            |
    1931.947     1237     994.8       47    SwPowerCap   |====================            |
    1982.982     1237     993.9       47    SwPowerCap   |====================            |
    2034.043     1237     993.9       47    SwPowerCap   |====================            |
    2084.112     1237     993.1       48    SwPowerCap   |====================            |
    2134.940     1237     993.1       48    SwPowerCap   |====================            |
    2185.255     1222     993.8       48    SwPowerCap   |====================            |
    2236.228     1222     993.8       48    SwPowerCap   |====================            |
    2286.515     1237     993.8       48    SwPowerCap   |====================            |
    2337.329     1237     993.8       48    SwPowerCap   |====================            |
    2387.535     1237     992.6       48    SwPowerCap   |====================            |
    2438.325     1237     992.6       48    SwPowerCap   |====================            |
    2488.424     1237     992.5       48    SwPowerCap   |====================            |
    2539.119     1237     992.5       48    SwPowerCap   |====================            |
    2590.107     1237     992.0       48    SwPowerCap   |====================            |
    2640.744     1237     992.0       48    SwPowerCap   |====================            |
    2691.788     1252     992.3       48    SwPowerCap   |====================            |
    2742.555     1252     992.3       48    SwPowerCap   |====================            |
    2793.537     1237     992.4       48    SwPowerCap   |====================            |
    2844.223     1237     992.4       48    SwPowerCap   |====================            |
    2895.220     1237     991.2       48    SwPowerCap   |====================            |
    2945.931     1237     991.2       48    SwPowerCap   |====================            |
    2996.991     1230     991.8       48    SwPowerCap   |====================            |
    3047.814     1230     991.8       48    SwPowerCap   |====================            |
    3097.866     1237     992.4       48    SwPowerCap   |====================            |
    3148.603     1237     992.4       48    SwPowerCap   |====================            |
    3198.748     1237     991.9       48    SwPowerCap   |====================            |
    3249.585     1237     991.9       48    SwPowerCap   |====================            |
    3299.752     1237     992.3       48    SwPowerCap   |====================            |
    3350.524     1237     992.3       48    SwPowerCap   |====================            |
    3400.745     1170     993.2       49    SwPowerCap   |===================             |
    3451.593     1170     993.2       49    SwPowerCap   |===================             |
    3501.758     1275     993.9       48    SwPowerCap   |=====================           |
    3552.596     1275     993.9       48    SwPowerCap   |=====================           |
    3602.764     1230     993.7       49    SwPowerCap   |====================            |
    3653.554     1230     993.7       49    SwPowerCap   |====================            |
    3703.623     1275     992.3       49    SwPowerCap   |=====================           |
    3754.450     1275     992.3       49    SwPowerCap   |=====================           |
    3804.692     1275     992.8       49    SwPowerCap   |=====================           |
    3855.613     1275     992.8       49    SwPowerCap   |=====================           |
    3905.697     1237     992.5       49    SwPowerCap   |====================            |
Average Runtime: 396.46 us
Average Throughput: 1386.66 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3946.204 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3885 J (avg 984.5 W over window)
SM Clock: avg 1331.9 MHz sd 128.4 MHz min 1237 MHz max 1965 MHz
Power: avg 888.8 W min 227.247 W max 1016.65 W
Temp: avg 45.9 C min 30 C max 49 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.798     1965     227.2       30          none   |================================|
      55.254     1965     249.7       30          none   |================================|
     105.679     1965     249.7       30          none   |================================|
     156.542     1372     352.6       40    SwPowerCap   |======================          |
     207.044     1372     352.6       40    SwPowerCap   |======================          |
     258.210     1320     428.1       41    SwPowerCap   |=====================           |
     308.595     1320     428.1       41    SwPowerCap   |=====================           |
     359.488     1357     509.6       42    SwPowerCap   |======================          |
     409.887     1357     509.6       42    SwPowerCap   |======================          |
     460.812     1357     586.4       44    SwPowerCap   |======================          |
     511.295     1357     586.4       44    SwPowerCap   |======================          |
     562.354     1237     662.4       45    SwPowerCap   |====================            |
     612.806     1237     662.4       45    SwPowerCap   |====================            |
     663.915     1320     729.1       44    SwPowerCap   |=====================           |
     714.264     1320     729.1       44    SwPowerCap   |=====================           |
     765.259     1312     804.2       45    SwPowerCap   |=====================           |
     815.529     1312     804.2       45    SwPowerCap   |=====================           |
     866.648     1305     879.8       45    SwPowerCap   |=====================           |
     916.814     1305     879.8       45    SwPowerCap   |=====================           |
     967.892     1320     956.3       46    SwPowerCap   |=====================           |
    1018.249     1320     956.3       46    SwPowerCap   |=====================           |
    1069.386     1312    1016.7       46    SwPowerCap   |=====================           |
    1119.584     1312    1016.7       46    SwPowerCap   |=====================           |
    1169.732     1305    1001.9       46    SwPowerCap   |=====================           |
    1219.804     1305    1001.9       46    SwPowerCap   |=====================           |
    1269.937     1312     997.9       46    SwPowerCap   |=====================           |
    1320.152     1312     997.9       46    SwPowerCap   |=====================           |
    1370.372     1290     994.3       47    SwPowerCap   |=====================           |
    1420.640     1290     994.3       47    SwPowerCap   |=====================           |
    1470.778     1312     989.0       47    SwPowerCap   |=====================           |
    1521.116     1312     989.0       47    SwPowerCap   |=====================           |
    1571.262     1290     987.8       47    SwPowerCap   |=====================           |
    1621.513     1290     987.8       47    SwPowerCap   |=====================           |
    1672.689     1312     996.4       47    SwPowerCap   |=====================           |
    1723.808     1312     996.4       47    SwPowerCap   |=====================           |
    1774.064     1312     997.8       47    SwPowerCap   |=====================           |
    1825.179     1312     997.8       47    SwPowerCap   |=====================           |
    1875.470     1290     996.8       47    SwPowerCap   |=====================           |
    1925.611     1290     996.8       47    SwPowerCap   |=====================           |
    1975.743     1305     995.8       47    SwPowerCap   |=====================           |
    2026.078     1305     995.8       47    SwPowerCap   |=====================           |
    2077.253     1312     993.8       47    SwPowerCap   |=====================           |
    2127.611     1312     993.8       47    SwPowerCap   |=====================           |
    2178.375     1290     994.1       47    SwPowerCap   |=====================           |
    2228.651     1290     994.1       47    SwPowerCap   |=====================           |
    2279.087     1290     994.6       48    SwPowerCap   |=====================           |
    2329.212     1290     994.6       48    SwPowerCap   |=====================           |
    2379.491     1305     994.6       47    SwPowerCap   |=====================           |
    2430.626     1305     994.6       47    SwPowerCap   |=====================           |
    2481.809     1290     995.1       48    SwPowerCap   |=====================           |
    2532.100     1290     995.1       48    SwPowerCap   |=====================           |
    2583.206     1290     995.7       48    SwPowerCap   |=====================           |
    2634.375     1290     995.7       48    SwPowerCap   |=====================           |
    2684.534     1305     995.2       48    SwPowerCap   |=====================           |
    2735.696     1312     995.2       48    SwPowerCap   |=====================           |
    2785.883     1312     995.8       48    SwPowerCap   |=====================           |
    2836.044     1290     995.8       48    SwPowerCap   |=====================           |
    2886.406     1290     995.8       48    SwPowerCap   |=====================           |
    2936.694     1290     995.6       48    SwPowerCap   |=====================           |
    2986.946     1290     995.6       48    SwPowerCap   |=====================           |
    3037.245     1305     995.8       48    SwPowerCap   |=====================           |
    3088.404     1305     995.8       48    SwPowerCap   |=====================           |
    3138.653     1305     996.1       48    SwPowerCap   |=====================           |
    3188.974     1305     996.1       48    SwPowerCap   |=====================           |
    3239.104     1290     996.2       48    SwPowerCap   |=====================           |
    3289.544     1290     996.2       48    SwPowerCap   |=====================           |
    3339.692     1312     996.7       48    SwPowerCap   |=====================           |
    3390.010     1312     996.7       48    SwPowerCap   |=====================           |
    3440.277     1312     996.1       48    SwPowerCap   |=====================           |
    3490.483     1312     996.1       48    SwPowerCap   |=====================           |
    3540.811     1312     995.2       48    SwPowerCap   |=====================           |
    3590.959     1312     995.2       48    SwPowerCap   |=====================           |
    3641.160     1305     995.2       48    SwPowerCap   |=====================           |
    3692.322     1305     995.2       48    SwPowerCap   |=====================           |
    3743.478     1305     995.9       49    SwPowerCap   |=====================           |
    3793.646     1305     995.9       49    SwPowerCap   |=====================           |
    3844.749     1290     995.9       49    SwPowerCap   |=====================           |
    3895.016     1290     995.9       49    SwPowerCap   |=====================           |
Average Runtime: 391.805 us
Average Throughput: 1403.14 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3918.051 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3891 J (avg 993.3 W over window)
SM Clock: avg 1337.2 MHz sd 128.2 MHz min 1290 MHz max 1965 MHz
Power: avg 887.2 W min 223.446 W max 1015.95 W
Temp: avg 46.5 C min 31 C max 49 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.393     1965     223.4       31          none   |================================|
      55.111     1965     266.7       31          none   |================================|
     105.713     1965     266.7       31          none   |================================|
     156.597     1327     351.8       40    SwPowerCap   |======================          |
     207.339     1327     351.8       40    SwPowerCap   |======================          |
     258.748     1342     419.3       42    SwPowerCap   |======================          |
     310.469     1342     419.3       42    SwPowerCap   |======================          |
     363.109     1357     517.7       43    SwPowerCap   |======================          |
     414.903     1357     517.7       43    SwPowerCap   |======================          |
     466.093     1357     599.5       44    SwPowerCap   |======================          |
     518.533     1357     599.5       44    SwPowerCap   |======================          |
     569.659     1305     671.1       45    SwPowerCap   |=====================           |
     620.288     1305     671.1       45    SwPowerCap   |=====================           |
     670.552     1305     730.1       45    SwPowerCap   |=====================           |
     721.081     1305     730.1       45    SwPowerCap   |=====================           |
     781.049     1312     806.2       45    SwPowerCap   |=====================           |
     833.149     1312     806.2       45    SwPowerCap   |=====================           |
     883.876     1305     895.4       46    SwPowerCap   |=====================           |
     934.520     1305     895.4       46    SwPowerCap   |=====================           |
     986.975     1320     971.0       46    SwPowerCap   |=====================           |
    1037.956     1320     971.0       46    SwPowerCap   |=====================           |
    1088.430     1320    1015.9       47    SwPowerCap   |=====================           |
    1139.296     1320    1015.9       47    SwPowerCap   |=====================           |
    1190.228     1290    1004.5       47    SwPowerCap   |=====================           |
    1240.781     1290    1004.5       47    SwPowerCap   |=====================           |
    1291.599     1290    1001.3       47    SwPowerCap   |=====================           |
    1342.536     1312     997.2       47    SwPowerCap   |=====================           |
    1394.558     1312     997.2       47    SwPowerCap   |=====================           |
    1445.597     1312     990.9       47    SwPowerCap   |=====================           |
    1496.530     1312     990.9       47    SwPowerCap   |=====================           |
    1550.850     1312     993.4       47    SwPowerCap   |=====================           |
    1601.222     1312     993.4       47    SwPowerCap   |=====================           |
    1652.619     1290     994.8       47    SwPowerCap   |=====================           |
    1703.874     1290     994.8       47    SwPowerCap   |=====================           |
    1754.366     1312     996.0       48    SwPowerCap   |=====================           |
    1804.847     1312     996.0       48    SwPowerCap   |=====================           |
    1855.249     1290     996.2       48    SwPowerCap   |=====================           |
    1906.056     1290     996.2       48    SwPowerCap   |=====================           |
    1956.651     1305     994.9       48    SwPowerCap   |=====================           |
    2007.944     1305     994.9       48    SwPowerCap   |=====================           |
    2058.392     1290     994.5       48    SwPowerCap   |=====================           |
    2113.065     1290     994.5       48    SwPowerCap   |=====================           |
    2163.907     1312     993.6       48    SwPowerCap   |=====================           |
    2215.044     1312     993.6       48    SwPowerCap   |=====================           |
    2269.733     1290     994.3       48    SwPowerCap   |=====================           |
    2321.429     1290     994.3       48    SwPowerCap   |=====================           |
    2374.337     1312     994.1       48    SwPowerCap   |=====================           |
    2426.752     1312     994.1       48    SwPowerCap   |=====================           |
    2477.753     1312     993.3       48    SwPowerCap   |=====================           |
    2529.762     1312     993.3       48    SwPowerCap   |=====================           |
    2580.937     1320     992.2       48    SwPowerCap   |=====================           |
    2631.527     1320     992.2       48    SwPowerCap   |=====================           |
    2686.225     1320     993.2       48    SwPowerCap   |=====================           |
    2736.735     1320     993.2       48    SwPowerCap   |=====================           |
    2788.515     1320     993.2       49    SwPowerCap   |=====================           |
    2843.057     1320     993.2       49    SwPowerCap   |=====================           |
    2893.666     1312     994.1       49    SwPowerCap   |=====================           |
    2944.285     1305     994.1       49    SwPowerCap   |=====================           |
    2995.055     1305     995.0       49    SwPowerCap   |=====================           |
    3047.933     1290     994.8       49    SwPowerCap   |=====================           |
    3098.397     1290     994.8       49    SwPowerCap   |=====================           |
    3148.879     1305     995.0       49    SwPowerCap   |=====================           |
    3203.541     1305     995.0       49    SwPowerCap   |=====================           |
    3254.357     1312     993.8       49    SwPowerCap   |=====================           |
    3305.167     1312     993.8       49    SwPowerCap   |=====================           |
    3357.133     1312     993.5       49    SwPowerCap   |=====================           |
    3407.689     1312     993.5       49    SwPowerCap   |=====================           |
    3458.248     1312     994.1       49    SwPowerCap   |=====================           |
    3509.106     1312     994.1       49    SwPowerCap   |=====================           |
    3559.596     1312     994.9       49    SwPowerCap   |=====================           |
    3610.443     1312     994.9       49    SwPowerCap   |=====================           |
    3661.187     1312     994.6       49    SwPowerCap   |=====================           |
    3712.119     1312     994.6       49    SwPowerCap   |=====================           |
    3763.037     1305     993.0       49    SwPowerCap   |=====================           |
    3813.722     1305     993.0       49    SwPowerCap   |=====================           |
    3865.225     1305     992.2       49    SwPowerCap   |=====================           |
Average Runtime: 390.277 us
Average Throughput: 1408.63 TFLOP/s
```

```
Shape: 16384 * 4096 * 4096
Allocated device memory
Initialized device memory
Window: 3953.773 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3895 J (avg 985.2 W over window)
SM Clock: avg 1324.3 MHz sd 129.2 MHz min 1267 MHz max 1965 MHz
Power: avg 888.0 W min 232.201 W max 1015.89 W
Temp: avg 57.1 C min 41 C max 60 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.627     1965     232.2       41          none   |================================|
      57.007     1965     254.0       41          none   |================================|
     108.155     1965     254.0       41          none   |================================|
     159.272     1342     329.9       50          none   |======================          |
     210.376     1342     329.9       50          none   |======================          |
     260.518     1342     429.3       51    SwPowerCap   |======================          |
     311.501     1342     429.3       51    SwPowerCap   |======================          |
     362.607     1342     512.7       53    SwPowerCap   |======================          |
     413.483     1342     512.7       53    SwPowerCap   |======================          |
     463.620     1342     591.5       54    SwPowerCap   |======================          |
     514.462     1342     591.5       54    SwPowerCap   |======================          |
     564.635     1297     667.7       55    SwPowerCap   |=====================           |
     615.338     1297     667.7       55    SwPowerCap   |=====================           |
     665.464     1267     737.2       56    SwPowerCap   |=====================           |
     716.225     1267     737.2       56    SwPowerCap   |=====================           |
     767.331     1297     810.7       56    SwPowerCap   |=====================           |
     818.115     1297     810.7       56    SwPowerCap   |=====================           |
     869.226     1290     868.7       56    SwPowerCap   |=====================           |
     920.071     1290     868.7       56    SwPowerCap   |=====================           |
     970.220     1290     955.8       57    SwPowerCap   |=====================           |
    1020.680     1290     955.8       57    SwPowerCap   |=====================           |
    1071.042     1297    1015.9       57    SwPowerCap   |=====================           |
    1122.026     1297    1015.9       57    SwPowerCap   |=====================           |
    1172.341     1305    1003.2       57    SwPowerCap   |=====================           |
    1223.340     1305    1003.2       57    SwPowerCap   |=====================           |
    1273.656     1297     999.0       57    SwPowerCap   |=====================           |
    1324.621     1297     999.0       57    SwPowerCap   |=====================           |
    1374.755     1297     996.0       58    SwPowerCap   |=====================           |
    1425.691     1297     996.0       58    SwPowerCap   |=====================           |
    1475.882     1297     992.0       58    SwPowerCap   |=====================           |
    1526.690     1297     992.0       58    SwPowerCap   |=====================           |
    1576.808     1275     989.5       58    SwPowerCap   |=====================           |
    1627.603     1275     989.5       58    SwPowerCap   |=====================           |
    1677.896     1297     992.3       58    SwPowerCap   |=====================           |
    1728.632     1297     992.3       58    SwPowerCap   |=====================           |
    1778.965     1297     992.6       58    SwPowerCap   |=====================           |
    1829.713     1297     992.6       58    SwPowerCap   |=====================           |
    1879.965     1297     993.7       58    SwPowerCap   |=====================           |
    1930.885     1297     993.7       58    SwPowerCap   |=====================           |
    1981.152     1297     995.3       59    SwPowerCap   |=====================           |
    2031.731     1297     995.3       59    SwPowerCap   |=====================           |
    2082.080     1297     995.2       59    SwPowerCap   |=====================           |
    2133.004     1297     995.2       59    SwPowerCap   |=====================           |
    2183.388     1297     995.6       59    SwPowerCap   |=====================           |
    2234.442     1297     995.6       59    SwPowerCap   |=====================           |
    2284.836     1290     994.3       59    SwPowerCap   |=====================           |
    2335.708     1290     994.3       59    SwPowerCap   |=====================           |
    2386.017     1297     994.0       59    SwPowerCap   |=====================           |
    2436.900     1297     994.0       59    SwPowerCap   |=====================           |
    2487.144     1297     994.0       59    SwPowerCap   |=====================           |
    2537.956     1297     994.0       59    SwPowerCap   |=====================           |
    2588.149     1297     994.9       59    SwPowerCap   |=====================           |
    2638.936     1297     994.9       59    SwPowerCap   |=====================           |
    2689.230     1297     995.4       59    SwPowerCap   |=====================           |
    2739.987     1297     995.4       59    SwPowerCap   |=====================           |
    2790.159     1297     995.2       59    SwPowerCap   |=====================           |
    2840.966     1297     995.2       59    SwPowerCap   |=====================           |
    2891.276     1275     994.4       59    SwPowerCap   |=====================           |
    2942.126     1297     994.4       59    SwPowerCap   |=====================           |
    2992.563     1297     994.2       59    SwPowerCap   |=====================           |
    3043.323     1275     994.2       59    SwPowerCap   |=====================           |
    3093.510     1275     993.6       59    SwPowerCap   |=====================           |
    3144.455     1290     993.2       59    SwPowerCap   |=====================           |
    3194.897     1290     993.2       59    SwPowerCap   |=====================           |
    3245.890     1297     994.1       59    SwPowerCap   |=====================           |
    3296.218     1297     994.1       59    SwPowerCap   |=====================           |
    3347.087     1297     994.1       60    SwPowerCap   |=====================           |
    3397.231     1297     994.1       60    SwPowerCap   |=====================           |
    3447.984     1297     994.1       60    SwPowerCap   |=====================           |
    3498.200     1297     994.0       60    SwPowerCap   |=====================           |
    3548.984     1297     993.5       60    SwPowerCap   |=====================           |
    3599.251     1297     993.5       60    SwPowerCap   |=====================           |
    3650.006     1290     992.4       60    SwPowerCap   |=====================           |
    3700.234     1290     992.4       60    SwPowerCap   |=====================           |
    3751.070     1297     992.4       60    SwPowerCap   |=====================           |
    3801.299     1297     992.4       60    SwPowerCap   |=====================           |
    3852.191     1290     992.7       60    SwPowerCap   |=====================           |
    3902.479     1290     992.7       60    SwPowerCap   |=====================           |
Average Runtime: 395.615 us
Average Throughput: 1389.62 TFLOP/s
```

</details>

### 8192x4096x16384

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4113.517 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3962 J (avg 963.3 W over window)
SM Clock: avg 1467.3 MHz sd 112.2 MHz min 1335 MHz max 1965 MHz
Power: avg 876.0 W min 223.205 W max 989.337 W
Temp: avg 50.9 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.663     1965     223.2       35          none   |================================|
      54.344     1965     261.4       35          none   |================================|
     105.434     1965     261.4       35          none   |================================|
     156.548     1455     350.9       44    SwPowerCap   |========================        |
     207.614     1455     350.9       44    SwPowerCap   |========================        |
     258.592     1440     433.3       46    SwPowerCap   |=======================         |
     309.749     1440     433.3       46    SwPowerCap   |=======================         |
     360.822     1365     509.6       46    SwPowerCap   |======================          |
     411.873     1365     509.6       46    SwPowerCap   |======================          |
     462.994     1537     591.3       48    SwPowerCap   |=========================       |
     513.120     1537     591.3       48    SwPowerCap   |=========================       |
     563.419     1380     663.9       49    SwPowerCap   |======================          |
     614.536     1380     663.9       49    SwPowerCap   |======================          |
     664.779     1440     726.0       49    SwPowerCap   |=======================         |
     715.920     1440     726.0       49    SwPowerCap   |=======================         |
     766.102     1410     803.8       50    SwPowerCap   |=======================         |
     816.958     1410     803.8       50    SwPowerCap   |=======================         |
     867.535     1380     873.7       50    SwPowerCap   |======================          |
     917.803     1380     873.7       50    SwPowerCap   |======================          |
     968.111     1380     947.3       50    SwPowerCap   |======================          |
    1019.187     1380     947.3       50    SwPowerCap   |======================          |
    1069.324     1530     989.3       50    SwPowerCap   |=========================       |
    1120.390     1530     989.3       50    SwPowerCap   |=========================       |
    1171.518     1530     981.5       52    SwPowerCap   |=========================       |
    1222.634     1530     981.5       52    SwPowerCap   |=========================       |
    1273.671     1425     976.4       51    SwPowerCap   |=======================         |
    1323.825     1425     976.4       51    SwPowerCap   |=======================         |
    1374.100     1440     972.9       51    SwPowerCap   |=======================         |
    1424.377     1440     972.9       51    SwPowerCap   |=======================         |
    1474.603     1507     973.5       52    SwPowerCap   |=========================       |
    1525.714     1507     973.5       52    SwPowerCap   |=========================       |
    1575.977     1410     966.2       52    SwPowerCap   |=======================         |
    1627.131     1410     966.2       52    SwPowerCap   |=======================         |
    1677.336     1522     971.1       50    SwPowerCap   |=========================       |
    1728.478     1522     971.1       50    SwPowerCap   |=========================       |
    1779.583     1537     966.4       52    SwPowerCap   |=========================       |
    1829.729     1537     966.4       52    SwPowerCap   |=========================       |
    1880.768     1485     971.6       53    SwPowerCap   |========================        |
    1930.936     1485     971.6       53    SwPowerCap   |========================        |
    1982.095     1477     970.8       53    SwPowerCap   |========================        |
    2032.706     1477     970.8       53    SwPowerCap   |========================        |
    2083.812     1402     982.2       53    SwPowerCap   |=======================         |
    2134.863     1402     982.2       53    SwPowerCap   |=======================         |
    2185.890     1500     972.1       52    SwPowerCap   |========================        |
    2236.985     1500     972.1       52    SwPowerCap   |========================        |
    2287.998     1440     970.0       52    SwPowerCap   |=======================         |
    2338.149     1440     970.0       52    SwPowerCap   |=======================         |
    2389.002     1485     975.2       53    SwPowerCap   |========================        |
    2439.256     1485     975.2       53    SwPowerCap   |========================        |
    2490.234     1350     980.5       53    SwPowerCap   |======================          |
    2541.810     1507     980.5       53    SwPowerCap   |=========================       |
    2592.732     1507     969.4       52    SwPowerCap   |=========================       |
    2643.191     1477     980.9       52    SwPowerCap   |========================        |
    2694.116     1477     980.9       53    SwPowerCap   |========================        |
    2744.421     1417     982.5       53    SwPowerCap   |=======================         |
    2795.401     1417     982.5       53    SwPowerCap   |=======================         |
    2845.779     1470     975.0       54    SwPowerCap   |========================        |
    2896.751     1470     975.0       54    SwPowerCap   |========================        |
    2947.309     1425     976.6       54    SwPowerCap   |=======================         |
    2998.261     1425     976.6       54    SwPowerCap   |=======================         |
    3048.946     1410     966.9       54    SwPowerCap   |=======================         |
    3099.852     1410     966.9       54    SwPowerCap   |=======================         |
    3150.243     1335     969.6       53    SwPowerCap   |======================          |
    3201.074     1335     969.6       53    SwPowerCap   |======================          |
    3252.258     1470     968.3       52    SwPowerCap   |========================        |
    3303.058     1470     968.3       52    SwPowerCap   |========================        |
    3353.244     1492     967.3       53    SwPowerCap   |========================        |
    3404.105     1492     967.3       53    SwPowerCap   |========================        |
    3454.286     1342     961.7       53    SwPowerCap   |======================          |
    3505.139     1342     961.7       53    SwPowerCap   |======================          |
    3555.551     1447     974.6       53    SwPowerCap   |========================        |
    3606.407     1447     974.6       53    SwPowerCap   |========================        |
    3656.835     1500     970.9       53    SwPowerCap   |========================        |
    3707.821     1500     970.9       53    SwPowerCap   |========================        |
    3758.355     1500     975.8       54    SwPowerCap   |========================        |
    3809.307     1500     975.8       54    SwPowerCap   |========================        |
    3859.458     1447     975.3       54    SwPowerCap   |========================        |
    3910.527     1447     975.3       54    SwPowerCap   |========================        |
    3960.810     1357     969.5       53    SwPowerCap   |======================          |
    4011.886     1357     969.5       53    SwPowerCap   |======================          |
    4062.401     1462     968.6       53    SwPowerCap   |========================        |
Average Runtime: 824.64 us
Average Throughput: 1333.32 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4221.397 ms (83 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4094 J (avg 970.0 W over window)
SM Clock: avg 1401.3 MHz sd 132.3 MHz min 1237 MHz max 1965 MHz
Power: avg 881.5 W min 240.137 W max 991.676 W
Temp: avg 47.3 C min 32 C max 50 C
Throttle: SwPowerCap

Trace (83 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.434     1965     240.1       32          none   |================================|
      59.364     1965     266.3       38          none   |================================|
     110.523     1965     266.3       38          none   |================================|
     160.635     1492     362.0       42    SwPowerCap   |========================        |
     211.640     1492     362.0       42    SwPowerCap   |========================        |
     261.802     1335     436.3       42    SwPowerCap   |======================          |
     312.720     1335     436.3       42    SwPowerCap   |======================          |
     362.812     1402     505.8       44    SwPowerCap   |=======================         |
     413.700     1402     505.8       44    SwPowerCap   |=======================         |
     463.812     1417     581.0       45    SwPowerCap   |=======================         |
     514.644     1417     581.0       45    SwPowerCap   |=======================         |
     565.702     1305     648.2       45    SwPowerCap   |=====================           |
     616.800     1305     648.2       45    SwPowerCap   |=====================           |
     667.939     1357     719.9       45    SwPowerCap   |======================          |
     718.090     1357     719.9       45    SwPowerCap   |======================          |
     769.040     1470     791.7       46    SwPowerCap   |========================        |
     820.108     1470     791.7       46    SwPowerCap   |========================        |
     871.302     1395     862.0       46    SwPowerCap   |=======================         |
     922.504     1395     862.0       46    SwPowerCap   |=======================         |
     973.671     1432     939.6       47    SwPowerCap   |=======================         |
    1024.793     1432     939.6       47    SwPowerCap   |=======================         |
    1075.905     1237     991.7       46    SwPowerCap   |====================            |
    1127.086     1237     991.7       46    SwPowerCap   |====================            |
    1177.238     1282     977.9       46    SwPowerCap   |=====================           |
    1227.392     1282     977.9       46    SwPowerCap   |=====================           |
    1278.520     1245     973.5       47    SwPowerCap   |====================            |
    1328.820     1245     973.5       47    SwPowerCap   |====================            |
    1379.959     1492     971.4       48    SwPowerCap   |========================        |
    1430.108     1492     971.4       48    SwPowerCap   |========================        |
    1480.413     1305     974.7       47    SwPowerCap   |=====================           |
    1531.537     1305     974.7       47    SwPowerCap   |=====================           |
    1581.806     1305     981.8       48    SwPowerCap   |=====================           |
    1631.946     1305     981.8       48    SwPowerCap   |=====================           |
    1682.971     1470     975.7       47    SwPowerCap   |========================        |
    1734.132     1470     975.7       47    SwPowerCap   |========================        |
    1785.199     1305     987.9       50    SwPowerCap   |=====================           |
    1835.349     1305     987.9       50    SwPowerCap   |=====================           |
    1886.287     1365     983.9       48    SwPowerCap   |======================          |
    1937.403     1387     980.4       48    SwPowerCap   |=======================         |
    1988.420     1387     980.4       48    SwPowerCap   |=======================         |
    2039.460     1305     977.6       48    SwPowerCap   |=====================           |
    2090.532     1305     977.6       48    SwPowerCap   |=====================           |
    2141.674     1372     975.2       48    SwPowerCap   |======================          |
    2192.768     1372     975.2       48    SwPowerCap   |======================          |
    2243.726     1305     978.3       48    SwPowerCap   |=====================           |
    2294.757     1305     978.3       48    SwPowerCap   |=====================           |
    2345.700     1455     975.6       48    SwPowerCap   |========================        |
    2396.636     1455     975.6       48    SwPowerCap   |========================        |
    2447.655     1545     983.4       50    SwPowerCap   |=========================       |
    2498.522     1545     983.4       50    SwPowerCap   |=========================       |
    2549.686     1365     983.1       49    SwPowerCap   |======================          |
    2600.521     1365     983.1       49    SwPowerCap   |======================          |
    2650.668     1485     990.5       50    SwPowerCap   |========================        |
    2701.464     1485     990.5       50    SwPowerCap   |========================        |
    2752.619     1305     975.1       49    SwPowerCap   |=====================           |
    2803.425     1305     975.1       49    SwPowerCap   |=====================           |
    2853.634     1395     973.7       49    SwPowerCap   |=======================         |
    2904.460     1395     973.7       49    SwPowerCap   |=======================         |
    2954.693     1417     974.3       49    SwPowerCap   |=======================         |
    3005.295     1417     974.3       49    SwPowerCap   |=======================         |
    3055.477     1372     981.8       50    SwPowerCap   |======================          |
    3106.459     1372     981.8       50    SwPowerCap   |======================          |
    3157.626     1372     982.5       49    SwPowerCap   |======================          |
    3208.575     1372     982.5       49    SwPowerCap   |======================          |
    3258.719     1417     980.0       49    SwPowerCap   |=======================         |
    3309.607     1417     980.0       49    SwPowerCap   |=======================         |
    3360.026     1402     989.7       49    SwPowerCap   |=======================         |
    3410.963     1402     989.7       49    SwPowerCap   |=======================         |
    3461.418     1372     976.1       49    SwPowerCap   |======================          |
    3512.382     1372     976.1       49    SwPowerCap   |======================          |
    3562.849     1485     970.9       50    SwPowerCap   |========================        |
    3613.764     1485     970.9       50    SwPowerCap   |========================        |
    3664.280     1477     973.7       50    SwPowerCap   |========================        |
    3715.269     1477     973.7       50    SwPowerCap   |========================        |
    3765.580     1417     977.3       50    SwPowerCap   |=======================         |
    3816.334     1417     977.3       50    SwPowerCap   |=======================         |
    3866.634     1387     978.6       49    SwPowerCap   |=======================         |
    3917.469     1387     978.6       49    SwPowerCap   |=======================         |
    3967.650     1305     979.5       49    SwPowerCap   |=====================           |
    4018.081     1305     979.5       49    SwPowerCap   |=====================           |
    4068.498     1237     977.1       50    SwPowerCap   |====================            |
    4119.629     1237     977.1       50    SwPowerCap   |====================            |
    4170.196     1395     975.1       49    SwPowerCap   |=======================         |
Average Runtime: 839.195 us
Average Throughput: 1310.2 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4069.372 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3994 J (avg 981.5 W over window)
SM Clock: avg 1460.0 MHz sd 119.6 MHz min 1312 MHz max 1965 MHz
Power: avg 876.9 W min 218.81 W max 1005.76 W
Temp: avg 51.2 C min 35 C max 54 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.704     1965     218.8       35          none   |================================|
      54.387     1965     224.0       35          none   |================================|
     105.562     1965     224.0       35          none   |================================|
     155.856     1680     326.2       46          none   |===========================     |
     206.998     1680     326.2       46          none   |===========================     |
     258.085     1470     409.5       47    SwPowerCap   |========================        |
     309.158     1470     409.5       47    SwPowerCap   |========================        |
     360.240     1492     488.8       48    SwPowerCap   |========================        |
     410.385     1492     488.8       48    SwPowerCap   |========================        |
     461.565     1530     576.5       50    SwPowerCap   |=========================       |
     511.694     1530     576.5       50    SwPowerCap   |=========================       |
     561.822     1417     652.1       49    SwPowerCap   |=======================         |
     612.896     1417     652.1       49    SwPowerCap   |=======================         |
     664.008     1342     731.9       49    SwPowerCap   |======================          |
     714.995     1342     731.9       49    SwPowerCap   |======================          |
     766.096     1387     801.6       49    SwPowerCap   |=======================         |
     817.101     1387     801.6       49    SwPowerCap   |=======================         |
     868.115     1387     860.6       49    SwPowerCap   |=======================         |
     919.170     1387     935.4       50    SwPowerCap   |=======================         |
     970.142     1387     935.4       50    SwPowerCap   |=======================         |
    1020.626     1417    1005.8       50    SwPowerCap   |=======================         |
    1071.664     1417    1005.8       50    SwPowerCap   |=======================         |
    1122.687     1342     980.2       51    SwPowerCap   |======================          |
    1173.786     1342     980.2       51    SwPowerCap   |======================          |
    1224.814     1440     972.5       51    SwPowerCap   |=======================         |
    1275.887     1440     972.5       51    SwPowerCap   |=======================         |
    1326.869     1560     981.2       53    SwPowerCap   |=========================       |
    1377.865     1560     981.2       53    SwPowerCap   |=========================       |
    1428.788     1462     973.5       52    SwPowerCap   |========================        |
    1479.801     1462     973.5       52    SwPowerCap   |========================        |
    1530.704     1402     966.1       51    SwPowerCap   |=======================         |
    1581.680     1402     966.1       51    SwPowerCap   |=======================         |
    1632.638     1492     972.1       53    SwPowerCap   |========================        |
    1683.586     1492     972.1       53    SwPowerCap   |========================        |
    1734.548     1500     972.6       53    SwPowerCap   |========================        |
    1785.515     1500     972.6       53    SwPowerCap   |========================        |
    1836.568     1357     972.0       51    SwPowerCap   |======================          |
    1887.606     1357     972.0       51    SwPowerCap   |======================          |
    1938.695     1455     970.3       52    SwPowerCap   |========================        |
    1989.823     1455     970.3       52    SwPowerCap   |========================        |
    2040.865     1470     978.1       53    SwPowerCap   |========================        |
    2091.968     1470     978.1       53    SwPowerCap   |========================        |
    2142.897     1387     985.7       53    SwPowerCap   |=======================         |
    2193.973     1387     985.7       53    SwPowerCap   |=======================         |
    2244.795     1372     987.4       52    SwPowerCap   |======================          |
    2295.925     1372     987.4       52    SwPowerCap   |======================          |
    2347.744     1470     978.6       53    SwPowerCap   |========================        |
    2397.900     1470     978.6       53    SwPowerCap   |========================        |
    2448.684     1402     980.4       53    SwPowerCap   |=======================         |
    2499.822     1402     980.4       53    SwPowerCap   |=======================         |
    2550.613     1402     978.6       53    SwPowerCap   |=======================         |
    2600.795     1402     978.6       53    SwPowerCap   |=======================         |
    2651.563     1417     977.0       53    SwPowerCap   |=======================         |
    2701.713     1417     977.0       53    SwPowerCap   |=======================         |
    2752.491     1477     984.6       53    SwPowerCap   |========================        |
    2802.688     1477     984.6       53    SwPowerCap   |========================        |
    2853.524     1455     984.7       53    SwPowerCap   |========================        |
    2904.121     1455     984.7       53    SwPowerCap   |========================        |
    2955.028     1485     989.5       54    SwPowerCap   |========================        |
    3005.563     1485     989.5       54    SwPowerCap   |========================        |
    3056.679     1470     984.4       54    SwPowerCap   |========================        |
    3107.238     1470     984.4       54    SwPowerCap   |========================        |
    3158.130     1312     982.3       53    SwPowerCap   |=====================           |
    3208.262     1312     982.3       53    SwPowerCap   |=====================           |
    3259.205     1387     981.3       53    SwPowerCap   |=======================         |
    3309.553     1387     981.3       53    SwPowerCap   |=======================         |
    3360.521     1447     975.9       53    SwPowerCap   |========================        |
    3410.962     1447     975.9       53    SwPowerCap   |========================        |
    3461.813     1432     974.5       54    SwPowerCap   |=======================         |
    3512.062     1432     974.5       54    SwPowerCap   |=======================         |
    3562.850     1372     978.6       53    SwPowerCap   |======================          |
    3612.997     1372     978.6       53    SwPowerCap   |======================          |
    3663.843     1485     980.7       54    SwPowerCap   |========================        |
    3713.997     1485     980.7       54    SwPowerCap   |========================        |
    3764.752     1425     978.1       54    SwPowerCap   |=======================         |
    3815.949     1425     978.1       54    SwPowerCap   |=======================         |
    3866.778     1507     981.3       54    SwPowerCap   |=========================       |
    3917.028     1507     981.3       54    SwPowerCap   |=========================       |
    3967.895     1462     981.8       54    SwPowerCap   |========================        |
    4018.351     1440     981.8       54    SwPowerCap   |=======================         |
Average Runtime: 808.11 us
Average Throughput: 1360.6 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4106.483 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4002 J (avg 974.7 W over window)
SM Clock: avg 1462.0 MHz sd 101.5 MHz min 1320 MHz max 1965 MHz
Power: avg 875.7 W min 214.458 W max 991.384 W
Temp: avg 55.8 C min 41 C max 60 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.185     1965     214.5       41          none   |================================|
      54.075     1965     214.5       41          none   |================================|
     105.064     1545     302.6       49          none   |=========================       |
     156.045     1545     302.6       49          none   |=========================       |
     206.974     1447     387.0       51    SwPowerCap   |========================        |
     257.968     1447     387.0       51    SwPowerCap   |========================        |
     308.865     1515     464.4       52    SwPowerCap   |=========================       |
     359.901     1515     464.4       52    SwPowerCap   |=========================       |
     410.937     1402     539.6       53    SwPowerCap   |=======================         |
     461.988     1402     539.6       53    SwPowerCap   |=======================         |
     512.943     1350     603.9       53    SwPowerCap   |======================          |
     563.975     1350     603.9       53    SwPowerCap   |======================          |
     614.911     1432     673.0       53    SwPowerCap   |=======================         |
     665.927     1432     673.0       53    SwPowerCap   |=======================         |
     716.990     1500     762.1       54    SwPowerCap   |========================        |
     767.982     1500     762.1       54    SwPowerCap   |========================        |
     818.977     1500     825.9       56    SwPowerCap   |========================        |
     869.923     1500     825.9       56    SwPowerCap   |========================        |
     920.930     1500     920.1       56    SwPowerCap   |========================        |
     971.894     1500     920.1       56    SwPowerCap   |========================        |
    1021.983     1477     982.6       57    SwPowerCap   |========================        |
    1072.938     1477     982.6       57    SwPowerCap   |========================        |
    1123.813     1440     991.4       57    SwPowerCap   |=======================         |
    1174.748     1440     991.4       57    SwPowerCap   |=======================         |
    1225.488     1350     980.8       55    SwPowerCap   |======================          |
    1276.576     1350     980.8       55    SwPowerCap   |======================          |
    1327.307     1477     981.2       56    SwPowerCap   |========================        |
    1377.425     1477     981.2       56    SwPowerCap   |========================        |
    1428.125     1462     983.7       56    SwPowerCap   |========================        |
    1478.230     1462     983.7       56    SwPowerCap   |========================        |
    1529.052     1417     980.3       56    SwPowerCap   |=======================         |
    1579.277     1417     980.3       56    SwPowerCap   |=======================         |
    1630.134     1410     982.5       56    SwPowerCap   |=======================         |
    1680.348     1410     982.5       56    SwPowerCap   |=======================         |
    1731.210     1515     987.6       57    SwPowerCap   |=========================       |
    1781.317     1515     987.6       57    SwPowerCap   |=========================       |
    1832.109     1350     983.8       57    SwPowerCap   |======================          |
    1883.095     1350     983.8       57    SwPowerCap   |======================          |
    1933.856     1500     971.0       57    SwPowerCap   |========================        |
    1984.917     1500     971.0       57    SwPowerCap   |========================        |
    2035.858     1387     970.5       57    SwPowerCap   |=======================         |
    2085.979     1387     970.5       57    SwPowerCap   |=======================         |
    2136.871     1425     968.4       57    SwPowerCap   |=======================         |
    2187.060     1425     968.4       57    SwPowerCap   |=======================         |
    2237.988     1440     976.9       57    SwPowerCap   |=======================         |
    2288.109     1440     976.9       57    SwPowerCap   |=======================         |
    2338.839     1477     973.1       57    SwPowerCap   |========================        |
    2389.130     1477     973.1       57    SwPowerCap   |========================        |
    2439.849     1440     977.4       57    SwPowerCap   |=======================         |
    2490.098     1522     977.4       57    SwPowerCap   |=========================       |
    2540.851     1522     967.5       56    SwPowerCap   |=========================       |
    2591.028     1522     980.8       56    SwPowerCap   |=========================       |
    2641.758     1522     980.8       58    SwPowerCap   |=========================       |
    2691.932     1387     982.4       57    SwPowerCap   |=======================         |
    2742.779     1387     982.4       57    SwPowerCap   |=======================         |
    2792.838     1432     974.1       57    SwPowerCap   |=======================         |
    2843.728     1432     974.1       57    SwPowerCap   |=======================         |
    2893.839     1507     977.9       58    SwPowerCap   |=========================       |
    2944.706     1507     977.9       58    SwPowerCap   |=========================       |
    2994.824     1372     979.4       57    SwPowerCap   |======================          |
    3045.370     1372     979.4       57    SwPowerCap   |======================          |
    3095.684     1507     976.8       58    SwPowerCap   |=========================       |
    3146.576     1507     976.8       58    SwPowerCap   |=========================       |
    3196.694     1462     979.1       58    SwPowerCap   |========================        |
    3247.585     1462     979.1       58    SwPowerCap   |========================        |
    3297.779     1387     976.6       58    SwPowerCap   |=======================         |
    3348.541     1387     976.6       58    SwPowerCap   |=======================         |
    3398.815     1425     969.8       57    SwPowerCap   |=======================         |
    3449.623     1425     969.8       57    SwPowerCap   |=======================         |
    3499.836     1492     972.9       58    SwPowerCap   |========================        |
    3550.529     1492     972.9       58    SwPowerCap   |========================        |
    3600.690     1320     967.0       57    SwPowerCap   |=====================           |
    3651.509     1320     967.0       57    SwPowerCap   |=====================           |
    3701.731     1620     962.5       60    SwPowerCap   |==========================      |
    3752.584     1620     962.5       60    SwPowerCap   |==========================      |
    3802.815     1477     969.6       58    SwPowerCap   |========================        |
    3853.681     1477     969.6       58    SwPowerCap   |========================        |
    3903.847     1387     966.5       58    SwPowerCap   |=======================         |
    3954.758     1387     966.5       58    SwPowerCap   |=======================         |
    4004.979     1387     964.9       58    SwPowerCap   |=======================         |
    4055.861     1387     964.9       58    SwPowerCap   |=======================         |
Average Runtime: 822.297 us
Average Throughput: 1337.12 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4112.020 ms (81 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3956 J (avg 962.2 W over window)
SM Clock: avg 1457.0 MHz sd 103.0 MHz min 1237 MHz max 1965 MHz
Power: avg 876.8 W min 214.651 W max 990.071 W
Temp: avg 51.9 C min 36 C max 55 C
Throttle: SwPowerCap

Trace (81 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.359     1965     214.7       36          none   |================================|
      60.133     1965     214.7       36          none   |================================|
     110.984     1507     306.1       45          none   |=========================       |
     161.171     1507     306.1       45          none   |=========================       |
     212.017     1417     386.7       46    SwPowerCap   |=======================         |
     262.199     1417     386.7       46    SwPowerCap   |=======================         |
     312.927     1522     468.3       48    SwPowerCap   |=========================       |
     362.978     1522     468.3       48    SwPowerCap   |=========================       |
     413.720     1485     541.3       49    SwPowerCap   |========================        |
     463.842     1485     541.3       49    SwPowerCap   |========================        |
     514.636     1552     622.9       51    SwPowerCap   |=========================       |
     564.726     1552     622.9       51    SwPowerCap   |=========================       |
     615.509     1410     700.6       50    SwPowerCap   |=======================         |
     665.696     1410     700.6       50    SwPowerCap   |=======================         |
     716.571     1237     776.2       50    SwPowerCap   |====================            |
     766.979     1237     776.2       50    SwPowerCap   |====================            |
     817.830     1432     842.4       51    SwPowerCap   |=======================         |
     868.167     1432     842.4       51    SwPowerCap   |=======================         |
     919.083     1372     924.6       53    SwPowerCap   |======================          |
     969.408     1372     924.6       53    SwPowerCap   |======================          |
    1019.791     1402     989.1       51    SwPowerCap   |=======================         |
    1070.102     1402     989.1       51    SwPowerCap   |=======================         |
    1120.878     1425     976.4       52    SwPowerCap   |=======================         |
    1171.060     1425     976.4       52    SwPowerCap   |=======================         |
    1221.822     1455     970.4       52    SwPowerCap   |========================        |
    1272.111     1455     970.4       52    SwPowerCap   |========================        |
    1322.929     1492     963.6       52    SwPowerCap   |========================        |
    1373.207     1492     963.6       52    SwPowerCap   |========================        |
    1423.992     1500     964.0       52    SwPowerCap   |========================        |
    1474.267     1500     964.0       52    SwPowerCap   |========================        |
    1525.096     1417     963.7       53    SwPowerCap   |=======================         |
    1575.354     1417     963.7       53    SwPowerCap   |=======================         |
    1626.219     1387     965.4       53    SwPowerCap   |=======================         |
    1676.438     1387     965.4       53    SwPowerCap   |=======================         |
    1727.262     1492     962.3       53    SwPowerCap   |========================        |
    1777.515     1492     962.3       53    SwPowerCap   |========================        |
    1828.331     1425     965.6       52    SwPowerCap   |=======================         |
    1878.577     1425     965.6       52    SwPowerCap   |=======================         |
    1929.471     1387     955.1       53    SwPowerCap   |=======================         |
    1979.784     1387     955.1       53    SwPowerCap   |=======================         |
    2029.822     1560     963.4       54    SwPowerCap   |=========================       |
    2080.085     1560     963.4       54    SwPowerCap   |=========================       |
    2130.875     1500     967.0       54    SwPowerCap   |========================        |
    2181.092     1500     967.0       54    SwPowerCap   |========================        |
    2231.819     1485     964.5       54    SwPowerCap   |========================        |
    2282.040     1485     964.5       54    SwPowerCap   |========================        |
    2332.788     1410     966.4       53    SwPowerCap   |=======================         |
    2383.000     1410     966.4       53    SwPowerCap   |=======================         |
    2433.846     1545     971.6       54    SwPowerCap   |=========================       |
    2484.097     1545     971.6       54    SwPowerCap   |=========================       |
    2535.018     1440     976.5       54    SwPowerCap   |=======================         |
    2585.269     1440     976.5       54    SwPowerCap   |=======================         |
    2636.161     1372     977.2       54    SwPowerCap   |======================          |
    2686.369     1372     977.2       54    SwPowerCap   |======================          |
    2737.325     1372     975.7       53    SwPowerCap   |======================          |
    2787.538     1372     975.7       53    SwPowerCap   |======================          |
    2838.390     1425     979.3       53    SwPowerCap   |=======================         |
    2889.372     1425     979.3       53    SwPowerCap   |=======================         |
    2940.245     1470     980.1       53    SwPowerCap   |========================        |
    2991.153     1470     980.1       53    SwPowerCap   |========================        |
    3041.668     1500     978.0       53    SwPowerCap   |========================        |
    3092.741     1500     978.0       53    SwPowerCap   |========================        |
    3143.722     1537     978.0       55    SwPowerCap   |=========================       |
    3193.830     1537     978.0       55    SwPowerCap   |=========================       |
    3244.738     1462     989.0       54    SwPowerCap   |========================        |
    3295.811     1462     989.0       54    SwPowerCap   |========================        |
    3346.813     1440     988.3       53    SwPowerCap   |=======================         |
    3397.871     1440     988.3       53    SwPowerCap   |=======================         |
    3448.827     1500     988.5       54    SwPowerCap   |========================        |
    3499.895     1500     988.5       54    SwPowerCap   |========================        |
    3550.852     1387     982.3       53    SwPowerCap   |=======================         |
    3601.908     1387     982.3       53    SwPowerCap   |=======================         |
    3652.948     1305     982.8       54    SwPowerCap   |=====================           |
    3703.915     1447     982.8       54    SwPowerCap   |========================        |
    3755.024     1447     976.6       53    SwPowerCap   |========================        |
    3805.934     1387     981.2       54    SwPowerCap   |=======================         |
    3856.907     1387     981.2       54    SwPowerCap   |=======================         |
    3907.875     1410     981.7       54    SwPowerCap   |=======================         |
    3958.958     1410     981.7       54    SwPowerCap   |=======================         |
    4009.854     1425     990.1       54    SwPowerCap   |=======================         |
    4060.690     1425     990.1       54    SwPowerCap   |=======================         |
Average Runtime: 823.52 us
Average Throughput: 1335.14 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4077.003 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3909 J (avg 959.0 W over window)
SM Clock: avg 1497.2 MHz sd 101.4 MHz min 1357 MHz max 1965 MHz
Power: avg 876.9 W min 227.988 W max 992.453 W
Temp: avg 46.1 C min 30 C max 51 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.325     1965     228.0       30          none   |================================|
      85.777     1965     228.0       30          none   |================================|
     135.860     1470     320.4       39    SwPowerCap   |========================        |
     186.791     1470     320.4       39    SwPowerCap   |========================        |
     236.893     1492     386.0       40    SwPowerCap   |========================        |
     287.666     1492     386.0       40    SwPowerCap   |========================        |
     337.903     1485     489.8       42    SwPowerCap   |========================        |
     388.676     1485     489.8       42    SwPowerCap   |========================        |
     438.947     1500     563.3       42    SwPowerCap   |========================        |
     489.731     1500     563.3       42    SwPowerCap   |========================        |
     539.997     1477     628.9       43    SwPowerCap   |========================        |
     590.803     1477     628.9       43    SwPowerCap   |========================        |
     641.032     1515     699.2       44    SwPowerCap   |=========================       |
     691.909     1515     699.2       44    SwPowerCap   |=========================       |
     742.010     1485     784.6       44    SwPowerCap   |========================        |
     792.936     1485     784.6       44    SwPowerCap   |========================        |
     843.137     1545     850.0       46    SwPowerCap   |=========================       |
     893.953     1545     850.0       46    SwPowerCap   |=========================       |
     944.123     1507     934.7       46    SwPowerCap   |=========================       |
     994.883     1507     934.7       46    SwPowerCap   |=========================       |
    1044.975     1357     992.5       45    SwPowerCap   |======================          |
    1095.715     1357     992.5       45    SwPowerCap   |======================          |
    1146.180     1515     978.0       46    SwPowerCap   |=========================       |
    1196.941     1515     978.0       46    SwPowerCap   |=========================       |
    1247.007     1515     979.4       47    SwPowerCap   |=========================       |
    1297.767     1515     979.4       47    SwPowerCap   |=========================       |
    1347.964     1357     977.8       45    SwPowerCap   |======================          |
    1398.773     1357     977.8       45    SwPowerCap   |======================          |
    1449.033     1410     968.8       46    SwPowerCap   |=======================         |
    1499.914     1410     968.8       46    SwPowerCap   |=======================         |
    1550.026     1380     966.0       46    SwPowerCap   |======================          |
    1600.934     1380     966.0       46    SwPowerCap   |======================          |
    1652.049     1582     969.7       48    SwPowerCap   |==========================      |
    1702.932     1582     969.7       48    SwPowerCap   |==========================      |
    1753.136     1537     965.4       47    SwPowerCap   |=========================       |
    1803.936     1537     965.4       47    SwPowerCap   |=========================       |
    1854.179     1560     955.9       47    SwPowerCap   |=========================       |
    1905.004     1560     955.9       47    SwPowerCap   |=========================       |
    1955.222     1537     955.1       47    SwPowerCap   |=========================       |
    2005.620     1537     955.1       47    SwPowerCap   |=========================       |
    2055.796     1552     955.0       47    SwPowerCap   |=========================       |
    2106.517     1552     955.0       47    SwPowerCap   |=========================       |
    2156.670     1530     963.0       48    SwPowerCap   |=========================       |
    2207.347     1530     963.0       48    SwPowerCap   |=========================       |
    2258.408     1440     962.6       48    SwPowerCap   |=======================         |
    2309.191     1440     962.6       48    SwPowerCap   |=======================         |
    2359.259     1492     958.6       47    SwPowerCap   |========================        |
    2409.957     1492     958.6       47    SwPowerCap   |========================        |
    2459.993     1530     970.0       48    SwPowerCap   |=========================       |
    2510.818     1530     970.0       48    SwPowerCap   |=========================       |
    2560.877     1462     971.4       48    SwPowerCap   |========================        |
    2611.701     1462     971.4       48    SwPowerCap   |========================        |
    2661.851     1575     978.0       49    SwPowerCap   |==========================      |
    2712.702     1575     978.0       49    SwPowerCap   |==========================      |
    2762.922     1395     981.4       48    SwPowerCap   |=======================         |
    2813.824     1395     981.4       48    SwPowerCap   |=======================         |
    2864.135     1485     988.6       48    SwPowerCap   |========================        |
    2915.011     1500     988.6       48    SwPowerCap   |========================        |
    2965.285     1500     985.2       47    SwPowerCap   |========================        |
    3016.246     1395     985.2       47    SwPowerCap   |=======================         |
    3066.443     1395     984.9       48    SwPowerCap   |=======================         |
    3117.235     1380     986.3       47    SwPowerCap   |======================          |
    3167.316     1380     986.3       47    SwPowerCap   |======================          |
    3218.080     1582     974.2       49    SwPowerCap   |==========================      |
    3269.148     1582     974.2       49    SwPowerCap   |==========================      |
    3319.926     1590     985.1       50    SwPowerCap   |==========================      |
    3369.986     1590     985.1       50    SwPowerCap   |==========================      |
    3420.714     1425     975.4       48    SwPowerCap   |=======================         |
    3470.756     1425     975.4       48    SwPowerCap   |=======================         |
    3521.514     1597     978.2       49    SwPowerCap   |==========================      |
    3571.691     1597     978.2       49    SwPowerCap   |==========================      |
    3622.485     1380     971.5       48    SwPowerCap   |======================          |
    3672.667     1380     971.5       48    SwPowerCap   |======================          |
    3723.521     1560     965.8       48    SwPowerCap   |=========================       |
    3773.726     1560     965.8       48    SwPowerCap   |=========================       |
    3824.499     1447     973.6       51    SwPowerCap   |========================        |
    3874.668     1447     973.6       51    SwPowerCap   |========================        |
    3925.438     1432     978.4       48    SwPowerCap   |=======================         |
    3975.566     1432     978.4       48    SwPowerCap   |=======================         |
    4025.847     1380     977.3       49    SwPowerCap   |======================          |
Average Runtime: 807.901 us
Average Throughput: 1360.95 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4078.219 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3962 J (avg 971.7 W over window)
SM Clock: avg 1486.7 MHz sd 103.3 MHz min 1357 MHz max 1965 MHz
Power: avg 875.6 W min 212.69 W max 990.317 W
Temp: avg 45.6 C min 30 C max 49 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.254     1965     212.7       30          none   |================================|
      83.021     1965     236.7       30          none   |================================|
     133.093     1515     323.1       39    SwPowerCap   |=========================       |
     183.828     1515     323.1       39    SwPowerCap   |=========================       |
     234.943     1447     399.6       40    SwPowerCap   |========================        |
     285.714     1447     399.6       40    SwPowerCap   |========================        |
     336.055     1462     464.3       41    SwPowerCap   |========================        |
     386.880     1462     464.3       41    SwPowerCap   |========================        |
     437.092     1492     557.5       42    SwPowerCap   |========================        |
     487.956     1492     557.5       42    SwPowerCap   |========================        |
     538.176     1567     629.7       44    SwPowerCap   |==========================      |
     589.087     1567     629.7       44    SwPowerCap   |==========================      |
     639.195     1410     721.8       44    SwPowerCap   |=======================         |
     690.073     1410     721.8       44    SwPowerCap   |=======================         |
     740.340     1432     793.9       44    SwPowerCap   |=======================         |
     791.226     1432     793.9       44    SwPowerCap   |=======================         |
     841.541     1530     864.0       44    SwPowerCap   |=========================       |
     892.437     1530     864.0       44    SwPowerCap   |=========================       |
     942.595     1380     933.1       44    SwPowerCap   |======================          |
     993.383     1380     933.1       44    SwPowerCap   |======================          |
    1044.019     1507     990.3       45    SwPowerCap   |=========================       |
    1094.842     1507     990.3       45    SwPowerCap   |=========================       |
    1144.943     1440     978.3       45    SwPowerCap   |=======================         |
    1195.719     1440     978.3       45    SwPowerCap   |=======================         |
    1245.912     1500     983.6       45    SwPowerCap   |========================        |
    1296.719     1500     983.6       45    SwPowerCap   |========================        |
    1347.041     1357     983.8       46    SwPowerCap   |======================          |
    1397.882     1357     983.8       46    SwPowerCap   |======================          |
    1448.120     1500     980.7       45    SwPowerCap   |========================        |
    1499.004     1500     980.7       45    SwPowerCap   |========================        |
    1549.390     1440     966.7       46    SwPowerCap   |=======================         |
    1600.336     1440     966.7       46    SwPowerCap   |=======================         |
    1650.691     1702     950.8       46    SwPowerCap   |============================    |
    1701.608     1702     950.8       46    SwPowerCap   |============================    |
    1751.959     1500     955.9       48    SwPowerCap   |========================        |
    1802.877     1500     955.9       48    SwPowerCap   |========================        |
    1853.225     1530     959.5       47    SwPowerCap   |=========================       |
    1904.119     1530     959.5       47    SwPowerCap   |=========================       |
    1954.342     1507     962.0       47    SwPowerCap   |=========================       |
    2004.578     1507     962.0       47    SwPowerCap   |=========================       |
    2054.851     1500     967.2       48    SwPowerCap   |========================        |
    2105.608     1500     967.2       48    SwPowerCap   |========================        |
    2155.872     1410     958.2       47    SwPowerCap   |=======================         |
    2206.659     1410     958.2       47    SwPowerCap   |=======================         |
    2257.732     1425     958.0       47    SwPowerCap   |=======================         |
    2308.608     1425     958.0       47    SwPowerCap   |=======================         |
    2358.833     1447     949.0       47    SwPowerCap   |========================        |
    2409.719     1447     949.0       47    SwPowerCap   |========================        |
    2459.975     1560     958.3       48    SwPowerCap   |=========================       |
    2510.875     1560     958.3       48    SwPowerCap   |=========================       |
    2561.082     1455     961.3       47    SwPowerCap   |========================        |
    2611.966     1455     961.3       47    SwPowerCap   |========================        |
    2662.145     1522     986.2       48    SwPowerCap   |=========================       |
    2713.054     1522     986.2       48    SwPowerCap   |=========================       |
    2763.169     1372     979.4       48    SwPowerCap   |======================          |
    2813.943     1372     979.4       48    SwPowerCap   |======================          |
    2865.056     1530     978.8       48    SwPowerCap   |=========================       |
    2915.810     1530     978.8       48    SwPowerCap   |=========================       |
    2966.005     1365     977.5       47    SwPowerCap   |======================          |
    3016.241     1365     977.5       47    SwPowerCap   |======================          |
    3066.436     1440     970.7       47    SwPowerCap   |=======================         |
    3117.263     1440     970.7       47    SwPowerCap   |=======================         |
    3167.519     1410     972.7       47    SwPowerCap   |=======================         |
    3218.279     1410     972.7       47    SwPowerCap   |=======================         |
    3268.575     1462     976.0       47    SwPowerCap   |========================        |
    3319.443     1462     976.0       47    SwPowerCap   |========================        |
    3369.656     1380     971.8       47    SwPowerCap   |======================          |
    3420.445     1380     971.8       47    SwPowerCap   |======================          |
    3470.703     1552     977.7       48    SwPowerCap   |=========================       |
    3521.596     1552     977.7       48    SwPowerCap   |=========================       |
    3571.667     1582     976.6       49    SwPowerCap   |==========================      |
    3622.553     1582     976.6       49    SwPowerCap   |==========================      |
    3672.667     1425     975.7       49    SwPowerCap   |=======================         |
    3723.528     1522     975.7       49    SwPowerCap   |=========================       |
    3773.707     1522     968.4       48    SwPowerCap   |=========================       |
    3824.602     1522     965.9       48    SwPowerCap   |=========================       |
    3874.815     1522     965.9       48    SwPowerCap   |=========================       |
    3925.639     1402     968.6       49    SwPowerCap   |=======================         |
    3975.851     1402     968.6       49    SwPowerCap   |=======================         |
    4026.859     1425     971.0       48    SwPowerCap   |=======================         |
Average Runtime: 817.15 us
Average Throughput: 1345.54 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4070.593 ms (80 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3980 J (avg 977.9 W over window)
SM Clock: avg 1435.2 MHz sd 114.9 MHz min 1245 MHz max 1965 MHz
Power: avg 880.2 W min 208.014 W max 1016.18 W
Temp: avg 52.0 C min 42 C max 55 C
Throttle: SwPowerCap

Trace (80 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.236     1965     208.0       42          none   |================================|
      70.019     1965     219.5       42          none   |================================|
     121.129     1567     320.5       47          none   |==========================      |
     171.252     1567     320.5       47          none   |==========================      |
     222.189     1432     404.1       47    SwPowerCap   |=======================         |
     273.282     1432     404.1       47    SwPowerCap   |=======================         |
     324.188     1417     486.4       48    SwPowerCap   |=======================         |
     374.310     1417     486.4       48    SwPowerCap   |=======================         |
     425.212     1417     568.3       49    SwPowerCap   |=======================         |
     476.303     1417     568.3       49    SwPowerCap   |=======================         |
     527.208     1537     646.6       50    SwPowerCap   |=========================       |
     577.351     1537     646.6       50    SwPowerCap   |=========================       |
     628.105     1500     727.1       51    SwPowerCap   |========================        |
     678.260     1500     727.1       51    SwPowerCap   |========================        |
     729.170     1425     805.5       51    SwPowerCap   |=======================         |
     780.293     1425     805.5       51    SwPowerCap   |=======================         |
     831.114     1410     875.6       51    SwPowerCap   |=======================         |
     881.280     1410     875.6       51    SwPowerCap   |=======================         |
     932.115     1462     946.8       52    SwPowerCap   |========================        |
     982.291     1462     946.8       52    SwPowerCap   |========================        |
    1032.390     1500    1016.2       52    SwPowerCap   |========================        |
    1082.700     1500    1016.2       52    SwPowerCap   |========================        |
    1133.571     1305     995.6       51    SwPowerCap   |=====================           |
    1183.812     1305     995.6       51    SwPowerCap   |=====================           |
    1234.606     1432     980.7       52    SwPowerCap   |=======================         |
    1284.724     1432     980.7       52    SwPowerCap   |=======================         |
    1335.474     1500     985.6       53    SwPowerCap   |========================        |
    1386.561     1500     985.6       53    SwPowerCap   |========================        |
    1437.413     1410     983.6       53    SwPowerCap   |=======================         |
    1488.532     1410     983.6       53    SwPowerCap   |=======================         |
    1539.340     1297     985.4       52    SwPowerCap   |=====================           |
    1589.513     1297     985.4       52    SwPowerCap   |=====================           |
    1640.248     1357     977.8       52    SwPowerCap   |======================          |
    1690.398     1357     977.8       52    SwPowerCap   |======================          |
    1741.144     1305     970.5       52    SwPowerCap   |=====================           |
    1791.588     1305     970.5       52    SwPowerCap   |=====================           |
    1842.434     1447     975.7       52    SwPowerCap   |========================        |
    1892.728     1447     975.7       52    SwPowerCap   |========================        |
    1943.496     1410     970.6       52    SwPowerCap   |=======================         |
    1993.795     1410     970.6       52    SwPowerCap   |=======================         |
    2044.237     1432     962.5       53    SwPowerCap   |=======================         |
    2095.370     1432     962.5       53    SwPowerCap   |=======================         |
    2146.327     1432     968.3       53    SwPowerCap   |=======================         |
    2196.424     1432     968.3       53    SwPowerCap   |=======================         |
    2247.259     1552     971.0       54    SwPowerCap   |=========================       |
    2297.642     1552     971.0       54    SwPowerCap   |=========================       |
    2348.463     1432     966.3       53    SwPowerCap   |=======================         |
    2398.722     1432     966.3       53    SwPowerCap   |=======================         |
    2449.626     1417     964.0       53    SwPowerCap   |=======================         |
    2500.075     1417     964.0       53    SwPowerCap   |=======================         |
    2550.861     1290     965.7       54    SwPowerCap   |=====================           |
    2601.054     1290     965.7       54    SwPowerCap   |=====================           |
    2651.739     1365     968.3       53    SwPowerCap   |======================          |
    2701.826     1365     968.3       53    SwPowerCap   |======================          |
    2752.629     1485     974.2       54    SwPowerCap   |========================        |
    2802.719     1485     974.2       54    SwPowerCap   |========================        |
    2853.488     1290     976.7       53    SwPowerCap   |=====================           |
    2904.587     1290     976.7       53    SwPowerCap   |=====================           |
    2955.315     1395     972.0       53    SwPowerCap   |=======================         |
    3006.019     1395     972.0       53    SwPowerCap   |=======================         |
    3057.053     1425     970.6       53    SwPowerCap   |=======================         |
    3107.484     1425     970.6       53    SwPowerCap   |=======================         |
    3158.426     1417     960.9       53    SwPowerCap   |=======================         |
    3208.924     1417     960.9       53    SwPowerCap   |=======================         |
    3259.887     1507     974.6       54    SwPowerCap   |=========================       |
    3310.289     1507     974.6       54    SwPowerCap   |=========================       |
    3361.187     1365     970.1       53    SwPowerCap   |======================          |
    3411.470     1365     970.1       53    SwPowerCap   |======================          |
    3462.426     1545     965.3       55    SwPowerCap   |=========================       |
    3512.808     1545     965.3       55    SwPowerCap   |=========================       |
    3563.825     1245     967.5       53    SwPowerCap   |====================            |
    3614.338     1245     967.5       53    SwPowerCap   |====================            |
    3665.240     1395     963.6       53    SwPowerCap   |=======================         |
    3715.512     1395     963.6       53    SwPowerCap   |=======================         |
    3766.306     1417     968.4       54    SwPowerCap   |=======================         |
    3816.510     1417     968.4       54    SwPowerCap   |=======================         |
    3867.317     1545     964.8       55    SwPowerCap   |=========================       |
    3917.452     1545     964.8       55    SwPowerCap   |=========================       |
    3968.216     1395     978.2       54    SwPowerCap   |=======================         |
    4019.277     1327     978.2       54    SwPowerCap   |======================          |
Average Runtime: 823.712 us
Average Throughput: 1334.82 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4109.170 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3948 J (avg 961.0 W over window)
SM Clock: avg 1471.1 MHz sd 116.6 MHz min 1305 MHz max 1965 MHz
Power: avg 874.7 W min 246.249 W max 997.424 W
Temp: avg 47.2 C min 30 C max 51 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       3.009     1965     246.2       30          none   |================================|
      62.428     1965     246.2       30          none   |================================|
     115.223     1627     342.5       37          none   |==========================      |
     166.768     1627     342.5       37          none   |==========================      |
     219.306     1470     421.0       41    SwPowerCap   |========================        |
     271.495     1470     421.0       41    SwPowerCap   |========================        |
     323.156     1537     497.5       42    SwPowerCap   |=========================       |
     374.253     1537     497.5       42    SwPowerCap   |=========================       |
     425.898     1507     573.9       44    SwPowerCap   |=========================       |
     478.039     1507     573.9       44    SwPowerCap   |=========================       |
     528.610     1477     649.0       45    SwPowerCap   |========================        |
     579.779     1477     649.0       45    SwPowerCap   |========================        |
     630.866     1455     704.0       45    SwPowerCap   |========================        |
     683.001     1455     704.0       45    SwPowerCap   |========================        |
     734.838     1522     795.3       46    SwPowerCap   |=========================       |
     786.101     1522     795.3       46    SwPowerCap   |=========================       |
     838.443     1305     866.7       47    SwPowerCap   |=====================           |
     890.831     1305     866.7       47    SwPowerCap   |=====================           |
     942.824     1485     942.7       46    SwPowerCap   |========================        |
     994.542     1485     942.7       46    SwPowerCap   |========================        |
    1047.387     1485     997.4       46    SwPowerCap   |========================        |
    1099.156     1485     997.4       46    SwPowerCap   |========================        |
    1151.116     1485     985.5       48    SwPowerCap   |========================        |
    1202.277     1485     985.5       48    SwPowerCap   |========================        |
    1254.145     1402     983.9       47    SwPowerCap   |=======================         |
    1305.255     1455     977.1       47    SwPowerCap   |========================        |
    1356.681     1455     977.1       47    SwPowerCap   |========================        |
    1407.490     1455     968.2       47    SwPowerCap   |========================        |
    1459.915     1455     968.2       47    SwPowerCap   |========================        |
    1511.266     1597     964.3       47    SwPowerCap   |==========================      |
    1563.108     1597     964.3       47    SwPowerCap   |==========================      |
    1615.811     1470     970.0       49    SwPowerCap   |========================        |
    1667.558     1470     970.0       49    SwPowerCap   |========================        |
    1720.296     1485     957.9       48    SwPowerCap   |========================        |
    1772.019     1485     957.9       48    SwPowerCap   |========================        |
    1823.973     1462     963.9       49    SwPowerCap   |========================        |
    1875.545     1462     963.9       49    SwPowerCap   |========================        |
    1928.132     1485     967.0       49    SwPowerCap   |========================        |
    1979.967     1485     967.0       49    SwPowerCap   |========================        |
    2032.639     1342     962.4       49    SwPowerCap   |======================          |
    2084.249     1342     962.4       49    SwPowerCap   |======================          |
    2135.905     1507     965.2       48    SwPowerCap   |=========================       |
    2187.219     1507     965.2       48    SwPowerCap   |=========================       |
    2238.381     1372     961.2       49    SwPowerCap   |======================          |
    2290.233     1372     961.2       49    SwPowerCap   |======================          |
    2342.492     1680     946.7       48    SwPowerCap   |===========================     |
    2393.832     1680     946.7       48    SwPowerCap   |===========================     |
    2445.730     1485     961.0       51    SwPowerCap   |========================        |
    2498.351     1485     961.0       51    SwPowerCap   |========================        |
    2550.298     1432     961.4       49    SwPowerCap   |=======================         |
    2601.811     1432     961.4       49    SwPowerCap   |=======================         |
    2653.068     1552     964.7       49    SwPowerCap   |=========================       |
    2705.192     1485     964.7       49    SwPowerCap   |========================        |
    2757.050     1485     970.4       50    SwPowerCap   |========================        |
    2809.481     1312     956.5       49    SwPowerCap   |=====================           |
    2861.269     1312     956.5       49    SwPowerCap   |=====================           |
    2911.964     1455     959.1       49    SwPowerCap   |========================        |
    2964.476     1455     959.1       49    SwPowerCap   |========================        |
    3015.822     1312     966.5       49    SwPowerCap   |=====================           |
    3067.510     1312     966.5       49    SwPowerCap   |=====================           |
    3119.857     1470     950.5       48    SwPowerCap   |========================        |
    3172.098     1470     950.5       48    SwPowerCap   |========================        |
    3223.382     1312     957.8       49    SwPowerCap   |=====================           |
    3275.186     1312     957.8       49    SwPowerCap   |=====================           |
    3327.638     1537     975.2       48    SwPowerCap   |=========================       |
    3379.650     1537     975.2       48    SwPowerCap   |=========================       |
    3430.703     1477     967.5       50    SwPowerCap   |========================        |
    3482.760     1477     967.5       50    SwPowerCap   |========================        |
    3534.263     1500     969.5       51    SwPowerCap   |========================        |
    3585.883     1500     969.5       51    SwPowerCap   |========================        |
    3637.581     1387     968.5       51    SwPowerCap   |=======================         |
    3688.716     1387     968.5       51    SwPowerCap   |=======================         |
    3741.562     1485     966.2       50    SwPowerCap   |========================        |
    3793.404     1485     966.2       50    SwPowerCap   |========================        |
    3845.545     1305     974.0       50    SwPowerCap   |=====================           |
    3898.139     1305     974.0       50    SwPowerCap   |=====================           |
    3950.581     1335     968.1       50    SwPowerCap   |======================          |
    4001.854     1335     968.1       50    SwPowerCap   |======================          |
    4054.020     1425     965.0       49    SwPowerCap   |=======================         |
Average Runtime: 827.232 us
Average Throughput: 1329.15 TFLOP/s
```

```
Shape: 8192 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4012.127 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3884 J (avg 968.3 W over window)
SM Clock: avg 1472.1 MHz sd 111.6 MHz min 1282 MHz max 1965 MHz
Power: avg 863.3 W min 152.175 W max 991.517 W
Temp: avg 51.8 C min 32 C max 55 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.246     1965     152.2       32          none   |================================|
      55.959     1965     156.7       33          none   |================================|
     106.054     1492     248.3       42          none   |========================        |
     157.075     1492     248.3       42    SwPowerCap   |========================        |
     208.091     1552     337.0       44    SwPowerCap   |=========================       |
     258.151     1552     337.0       44    SwPowerCap   |=========================       |
     309.159     1492     416.2       46    SwPowerCap   |========================        |
     360.238     1492     416.2       46    SwPowerCap   |========================        |
     411.200     1485     507.5       48    SwPowerCap   |========================        |
     461.283     1485     507.5       48    SwPowerCap   |========================        |
     511.325     1387     594.7       48    SwPowerCap   |=======================         |
     562.338     1387     594.7       48    SwPowerCap   |=======================         |
     613.350     1410     665.6       48    SwPowerCap   |=======================         |
     664.303     1410     665.6       48    SwPowerCap   |=======================         |
     715.357     1425     749.8       50    SwPowerCap   |=======================         |
     766.297     1425     749.8       50    SwPowerCap   |=======================         |
     817.328     1297     823.6       50    SwPowerCap   |=====================           |
     868.290     1297     823.6       50    SwPowerCap   |=====================           |
     918.380     1447     898.8       52    SwPowerCap   |========================        |
     969.229     1447     898.8       52    SwPowerCap   |========================        |
    1020.184     1462     981.5       51    SwPowerCap   |========================        |
    1071.148     1462     981.5       51    SwPowerCap   |========================        |
    1122.033     1395     969.9       52    SwPowerCap   |=======================         |
    1173.041     1395     969.9       52    SwPowerCap   |=======================         |
    1223.908     1282     957.7       51    SwPowerCap   |=====================           |
    1274.867     1282     957.7       51    SwPowerCap   |=====================           |
    1325.741     1560     963.6       54    SwPowerCap   |=========================       |
    1376.643     1560     963.6       54    SwPowerCap   |=========================       |
    1427.558     1500     965.3       54    SwPowerCap   |========================        |
    1478.567     1500     965.3       54    SwPowerCap   |========================        |
    1529.544     1680     957.9       55    SwPowerCap   |===========================     |
    1580.502     1680     957.9       55    SwPowerCap   |===========================     |
    1631.497     1297     968.7       53    SwPowerCap   |=====================           |
    1682.418     1297     968.7       53    SwPowerCap   |=====================           |
    1733.391     1492     960.8       53    SwPowerCap   |========================        |
    1784.297     1492     960.8       53    SwPowerCap   |========================        |
    1835.234     1537     963.4       54    SwPowerCap   |=========================       |
    1886.155     1537     963.4       54    SwPowerCap   |=========================       |
    1937.032     1455     962.7       54    SwPowerCap   |========================        |
    1987.938     1455     962.7       54    SwPowerCap   |========================        |
    2038.920     1515     966.3       54    SwPowerCap   |=========================       |
    2089.926     1515     966.3       54    SwPowerCap   |=========================       |
    2140.564     1537     972.5       55    SwPowerCap   |=========================       |
    2190.691     1537     972.5       55    SwPowerCap   |=========================       |
    2241.497     1485     977.0       55    SwPowerCap   |========================        |
    2292.520     1485     977.0       55    SwPowerCap   |========================        |
    2343.221     1432     969.6       55    SwPowerCap   |=======================         |
    2393.355     1432     969.6       55    SwPowerCap   |=======================         |
    2444.098     1492     967.8       55    SwPowerCap   |========================        |
    2494.217     1492     967.8       55    SwPowerCap   |========================        |
    2544.989     1530     975.8       55    SwPowerCap   |=========================       |
    2596.104     1530     975.8       55    SwPowerCap   |=========================       |
    2646.878     1455     974.6       54    SwPowerCap   |========================        |
    2697.002     1455     974.6       54    SwPowerCap   |========================        |
    2747.837     1530     977.6       54    SwPowerCap   |=========================       |
    2798.014     1530     977.6       54    SwPowerCap   |=========================       |
    2848.886     1372     979.6       55    SwPowerCap   |======================          |
    2899.039     1372     979.6       55    SwPowerCap   |======================          |
    2949.881     1507     991.5       54    SwPowerCap   |=========================       |
    2999.988     1507     991.5       54    SwPowerCap   |=========================       |
    3050.882     1380     987.9       54    SwPowerCap   |======================          |
    3101.024     1380     987.9       54    SwPowerCap   |======================          |
    3151.784     1402     979.3       54    SwPowerCap   |=======================         |
    3201.869     1402     979.3       54    SwPowerCap   |=======================         |
    3252.623     1485     978.6       54    SwPowerCap   |========================        |
    3302.794     1485     978.6       54    SwPowerCap   |========================        |
    3353.517     1500     986.9       54    SwPowerCap   |========================        |
    3403.622     1500     986.9       54    SwPowerCap   |========================        |
    3454.351     1432     979.5       54    SwPowerCap   |=======================         |
    3504.478     1432     979.5       54    SwPowerCap   |=======================         |
    3555.213     1552     984.5       54    SwPowerCap   |=========================       |
    3606.302     1335     984.5       54    SwPowerCap   |======================          |
    3657.039     1335     975.4       53    SwPowerCap   |======================          |
    3708.097     1492     977.3       53    SwPowerCap   |========================        |
    3758.767     1492     977.3       53    SwPowerCap   |========================        |
    3808.845     1425     972.8       53    SwPowerCap   |=======================         |
    3859.677     1425     972.8       53    SwPowerCap   |=======================         |
    3909.955     1455     965.9       53    SwPowerCap   |========================        |
    3960.790     1455     965.9       53    SwPowerCap   |========================        |
Average Runtime: 796.403 us
Average Throughput: 1380.6 TFLOP/s
```

</details>

### 16384x4096x16384

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 4012.049 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3988 J (avg 994.2 W over window)
SM Clock: avg 1231.3 MHz sd 148.1 MHz min 1162 MHz max 1965 MHz
Power: avg 890.0 W min 213.046 W max 1008.62 W
Temp: avg 45.8 C min 30 C max 49 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.670     1965     213.0       30          none   |================================|
      57.485     1965     264.5       30          none   |================================|
     108.598     1965     264.5       30          none   |================================|
     159.559     1170     348.4       39    SwPowerCap   |===================             |
     210.624     1170     348.4       39    SwPowerCap   |===================             |
     261.543     1275     431.5       41    SwPowerCap   |=====================           |
     312.700     1275     431.5       41    SwPowerCap   |=====================           |
     363.680     1252     517.1       43    SwPowerCap   |====================            |
     413.987     1252     517.1       43    SwPowerCap   |====================            |
     464.861     1252     599.9       44    SwPowerCap   |====================            |
     515.046     1252     599.9       44    SwPowerCap   |====================            |
     565.815     1162     672.9       44    SwPowerCap   |===================             |
     616.016     1162     672.9       44    SwPowerCap   |===================             |
     666.829     1177     745.8       44    SwPowerCap   |===================             |
     717.024     1177     745.8       44    SwPowerCap   |===================             |
     767.870     1177     819.8       44    SwPowerCap   |===================             |
     818.072     1177     819.8       44    SwPowerCap   |===================             |
     868.939     1237     896.8       45    SwPowerCap   |====================            |
     919.083     1237     896.8       45    SwPowerCap   |====================            |
     970.064     1185     957.2       45    SwPowerCap   |===================             |
    1021.085     1185     957.2       45    SwPowerCap   |===================             |
    1071.991     1200    1008.6       46    SwPowerCap   |====================            |
    1122.203     1200    1008.6       46    SwPowerCap   |====================            |
    1173.167     1185    1001.8       46    SwPowerCap   |===================             |
    1223.418     1185    1001.8       46    SwPowerCap   |===================             |
    1274.378     1237     997.8       46    SwPowerCap   |====================            |
    1324.871     1237     997.8       46    SwPowerCap   |====================            |
    1375.851     1222     992.5       46    SwPowerCap   |====================            |
    1426.179     1222     992.5       46    SwPowerCap   |====================            |
    1477.009     1177     987.7       46    SwPowerCap   |===================             |
    1527.213     1177     987.7       46    SwPowerCap   |===================             |
    1578.025     1207     988.7       46    SwPowerCap   |====================            |
    1628.269     1207     988.7       46    SwPowerCap   |====================            |
    1679.084     1200     993.0       47    SwPowerCap   |====================            |
    1730.205     1200     993.0       47    SwPowerCap   |====================            |
    1781.009     1215     994.5       47    SwPowerCap   |====================            |
    1832.158     1215     994.5       47    SwPowerCap   |====================            |
    1882.998     1185     993.3       47    SwPowerCap   |===================             |
    1933.112     1185     993.3       47    SwPowerCap   |===================             |
    1983.956     1200     993.5       47    SwPowerCap   |====================            |
    2034.846     1200     993.5       47    SwPowerCap   |====================            |
    2085.839     1185     993.3       47    SwPowerCap   |===================             |
    2136.085     1185     993.3       47    SwPowerCap   |===================             |
    2187.050     1222     990.3       47    SwPowerCap   |====================            |
    2237.396     1222     990.3       47    SwPowerCap   |====================            |
    2288.375     1215     991.6       47    SwPowerCap   |====================            |
    2338.743     1215     991.6       47    SwPowerCap   |====================            |
    2389.711     1200     990.8       48    SwPowerCap   |====================            |
    2440.032     1200     990.8       48    SwPowerCap   |====================            |
    2490.967     1237     990.5       48    SwPowerCap   |====================            |
    2541.406     1237     990.5       48    SwPowerCap   |====================            |
    2592.344     1222     992.3       48    SwPowerCap   |====================            |
    2642.714     1222     992.3       48    SwPowerCap   |====================            |
    2693.649     1170     992.0       48    SwPowerCap   |===================             |
    2743.789     1170     992.0       48    SwPowerCap   |===================             |
    2794.633     1177     991.0       48    SwPowerCap   |===================             |
    2844.764     1177     991.0       48    SwPowerCap   |===================             |
    2895.555     1192     991.4       48    SwPowerCap   |===================             |
    2946.697     1192     991.4       48    SwPowerCap   |===================             |
    2997.577     1170     992.1       48    SwPowerCap   |===================             |
    3048.449     1170     992.1       48    SwPowerCap   |===================             |
    3099.445     1192     991.0       48    SwPowerCap   |===================             |
    3150.576     1177     994.5       48    SwPowerCap   |===================             |
    3201.382     1177     994.5       48    SwPowerCap   |===================             |
    3251.778     1192     993.3       48    SwPowerCap   |===================             |
    3302.626     1192     993.3       48    SwPowerCap   |===================             |
    3353.031     1200     992.8       48    SwPowerCap   |====================            |
    3403.931     1200     992.8       48    SwPowerCap   |====================            |
    3454.376     1222     992.9       48    SwPowerCap   |====================            |
    3505.393     1222     992.9       48    SwPowerCap   |====================            |
    3555.760     1185     990.0       48    SwPowerCap   |===================             |
    3606.705     1185     990.0       48    SwPowerCap   |===================             |
    3657.205     1177     988.7       48    SwPowerCap   |===================             |
    3708.152     1177     988.7       48    SwPowerCap   |===================             |
    3758.625     1230     992.6       49    SwPowerCap   |====================            |
    3809.594     1230     992.6       49    SwPowerCap   |====================            |
    3859.985     1215     992.4       49    SwPowerCap   |====================            |
    3911.019     1215     992.4       49    SwPowerCap   |====================            |
    3961.178     1177     991.1       49    SwPowerCap   |===================             |
Average Runtime: 1597.73 us
Average Throughput: 1376.34 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 3873.622 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3789 J (avg 978.3 W over window)
SM Clock: avg 1350.7 MHz sd 102.6 MHz min 1267 MHz max 1965 MHz
Power: avg 891.5 W min 245.965 W max 1015.34 W
Temp: avg 50.4 C min 34 C max 53 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.382     1965     246.0       34          none   |================================|
      64.753     1965     246.0       34          none   |================================|
     114.966     1350     325.1       44    SwPowerCap   |======================          |
     166.152     1350     325.1       44    SwPowerCap   |======================          |
     216.470     1365     399.8       45    SwPowerCap   |======================          |
     267.603     1365     399.8       45    SwPowerCap   |======================          |
     317.935     1387     491.1       47    SwPowerCap   |=======================         |
     370.212     1387     491.1       47    SwPowerCap   |=======================         |
     420.514     1372     571.3       48    SwPowerCap   |======================          |
     471.565     1372     571.3       48    SwPowerCap   |======================          |
     521.903     1267     644.1       48    SwPowerCap   |=====================           |
     572.764     1267     644.1       48    SwPowerCap   |=====================           |
     623.237     1350     703.5       48    SwPowerCap   |======================          |
     674.131     1350     703.5       48    SwPowerCap   |======================          |
     724.728     1320     790.7       49    SwPowerCap   |=====================           |
     775.651     1320     790.7       49    SwPowerCap   |=====================           |
     826.149     1335     865.8       50    SwPowerCap   |======================          |
     877.177     1335     865.8       50    SwPowerCap   |======================          |
     927.617     1350     927.9       50    SwPowerCap   |======================          |
     978.625     1350     927.9       50    SwPowerCap   |======================          |
    1029.792     1335    1015.3       50    SwPowerCap   |======================          |
    1080.794     1335    1015.3       50    SwPowerCap   |======================          |
    1131.243     1320    1002.0       50    SwPowerCap   |=====================           |
    1182.411     1320    1002.0       50    SwPowerCap   |=====================           |
    1232.772     1342     999.6       50    SwPowerCap   |======================          |
    1282.977     1342     999.6       50    SwPowerCap   |======================          |
    1333.302     1335     995.5       51    SwPowerCap   |======================          |
    1384.444     1335     995.5       51    SwPowerCap   |======================          |
    1435.619     1335     989.7       51    SwPowerCap   |======================          |
    1485.869     1335     989.7       51    SwPowerCap   |======================          |
    1536.072     1335     991.2       51    SwPowerCap   |======================          |
    1587.299     1335     991.2       51    SwPowerCap   |======================          |
    1638.543     1335     994.2       51    SwPowerCap   |======================          |
    1688.746     1335     994.2       51    SwPowerCap   |======================          |
    1739.172     1335     993.5       51    SwPowerCap   |======================          |
    1790.386     1335     993.5       51    SwPowerCap   |======================          |
    1841.552     1327     993.4       51    SwPowerCap   |======================          |
    1892.741     1327     993.4       51    SwPowerCap   |======================          |
    1943.866     1335     994.3       52    SwPowerCap   |======================          |
    1994.978     1335     994.3       52    SwPowerCap   |======================          |
    2045.844     1335     994.3       52    SwPowerCap   |======================          |
    2097.133     1335     994.3       52    SwPowerCap   |======================          |
    2148.389     1320     994.7       52    SwPowerCap   |=====================           |
    2199.621     1320     994.7       52    SwPowerCap   |=====================           |
    2249.854     1335     996.4       52    SwPowerCap   |======================          |
    2300.216     1335     996.4       52    SwPowerCap   |======================          |
    2350.470     1335     997.4       52    SwPowerCap   |======================          |
    2400.722     1335     997.4       52    SwPowerCap   |======================          |
    2451.946     1320     996.1       52    SwPowerCap   |=====================           |
    2503.210     1320     996.1       52    SwPowerCap   |=====================           |
    2553.541     1335     996.3       52    SwPowerCap   |======================          |
    2603.881     1335     996.3       52    SwPowerCap   |======================          |
    2655.150     1335     996.4       52    SwPowerCap   |======================          |
    2705.395     1335     996.4       52    SwPowerCap   |======================          |
    2755.770     1335     997.8       52    SwPowerCap   |======================          |
    2807.029     1320     997.8       52    SwPowerCap   |=====================           |
    2858.198     1320     998.4       52    SwPowerCap   |=====================           |
    2909.306     1320     997.0       52    SwPowerCap   |=====================           |
    2960.438     1320     997.0       52    SwPowerCap   |=====================           |
    3011.025     1335     996.8       52    SwPowerCap   |======================          |
    3062.151     1335     996.8       52    SwPowerCap   |======================          |
    3113.380     1335     998.0       53    SwPowerCap   |======================          |
    3164.667     1335     998.0       53    SwPowerCap   |======================          |
    3215.865     1320     997.8       53    SwPowerCap   |=====================           |
    3266.095     1320     997.8       53    SwPowerCap   |=====================           |
    3316.354     1335     997.2       53    SwPowerCap   |======================          |
    3366.585     1335     997.2       53    SwPowerCap   |======================          |
    3417.761     1327     998.7       53    SwPowerCap   |======================          |
    3467.959     1327     998.7       53    SwPowerCap   |======================          |
    3519.165     1320     998.0       53    SwPowerCap   |=====================           |
    3569.445     1320     998.0       53    SwPowerCap   |=====================           |
    3619.701     1342     997.1       53    SwPowerCap   |======================          |
    3670.058     1342     997.1       53    SwPowerCap   |======================          |
    3720.453     1327     996.2       53    SwPowerCap   |======================          |
    3771.653     1327     996.2       53    SwPowerCap   |======================          |
    3821.842     1335     995.7       53    SwPowerCap   |======================          |
Average Runtime: 1549.24 us
Average Throughput: 1419.42 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 3924.518 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3877 J (avg 988.0 W over window)
SM Clock: avg 1323.7 MHz sd 79.5 MHz min 1237 MHz max 1965 MHz
Power: avg 895.9 W min 229.96 W max 1005.83 W
Temp: avg 50.0 C min 35 C max 52 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.151     1965     230.0       35          none   |================================|
      76.539     1447     303.4       35          none   |========================        |
     127.449     1447     303.4       35          none   |========================        |
     178.473     1320     389.1       45    SwPowerCap   |=====================           |
     229.376     1320     389.1       45    SwPowerCap   |=====================           |
     280.326     1380     472.7       46    SwPowerCap   |======================          |
     331.199     1380     472.7       46    SwPowerCap   |======================          |
     382.164     1372     534.7       48    SwPowerCap   |======================          |
     433.024     1372     534.7       48    SwPowerCap   |======================          |
     483.117     1305     625.3       49    SwPowerCap   |=====================           |
     533.939     1305     625.3       49    SwPowerCap   |=====================           |
     584.989     1305     683.9       49    SwPowerCap   |=====================           |
     635.747     1305     683.9       49    SwPowerCap   |=====================           |
     686.827     1297     772.9       50    SwPowerCap   |=====================           |
     737.640     1297     772.9       50    SwPowerCap   |=====================           |
     787.760     1305     846.4       50    SwPowerCap   |=====================           |
     838.643     1305     846.4       50    SwPowerCap   |=====================           |
     889.000     1327     920.0       51    SwPowerCap   |======================          |
     939.789     1327     920.0       51    SwPowerCap   |======================          |
     990.015     1305     995.6       51    SwPowerCap   |=====================           |
    1040.548     1305     995.6       51    SwPowerCap   |=====================           |
    1090.666     1327    1005.8       51    SwPowerCap   |======================          |
    1141.376     1327    1005.8       51    SwPowerCap   |======================          |
    1192.454     1305    1000.4       51    SwPowerCap   |=====================           |
    1243.190     1305    1000.4       51    SwPowerCap   |=====================           |
    1293.277     1237     995.7       52    SwPowerCap   |====================            |
    1344.122     1237     995.7       52    SwPowerCap   |====================            |
    1394.369     1305     991.1       52    SwPowerCap   |=====================           |
    1445.253     1305     991.1       52    SwPowerCap   |=====================           |
    1495.597     1327     991.8       51    SwPowerCap   |======================          |
    1546.479     1327     991.8       51    SwPowerCap   |======================          |
    1596.884     1297     994.3       52    SwPowerCap   |=====================           |
    1647.741     1297     994.3       52    SwPowerCap   |=====================           |
    1698.213     1305     995.1       51    SwPowerCap   |=====================           |
    1749.044     1305     995.1       51    SwPowerCap   |=====================           |
    1799.273     1305     996.5       51    SwPowerCap   |=====================           |
    1850.168     1305     996.5       51    SwPowerCap   |=====================           |
    1900.393     1327     997.8       51    SwPowerCap   |======================          |
    1951.197     1327     997.8       51    SwPowerCap   |======================          |
    2001.298     1305     996.1       51    SwPowerCap   |=====================           |
    2052.019     1305     996.1       51    SwPowerCap   |=====================           |
    2102.090     1305     995.7       52    SwPowerCap   |=====================           |
    2152.907     1305     995.7       52    SwPowerCap   |=====================           |
    2203.170     1305     994.8       51    SwPowerCap   |=====================           |
    2253.909     1305     994.8       51    SwPowerCap   |=====================           |
    2304.222     1327     994.8       51    SwPowerCap   |======================          |
    2355.026     1327     994.8       51    SwPowerCap   |======================          |
    2405.423     1305     994.6       51    SwPowerCap   |=====================           |
    2456.279     1305     994.6       51    SwPowerCap   |=====================           |
    2506.579     1305     993.8       51    SwPowerCap   |=====================           |
    2557.404     1305     993.8       51    SwPowerCap   |=====================           |
    2607.641     1305     992.5       52    SwPowerCap   |=====================           |
    2658.530     1305     992.5       52    SwPowerCap   |=====================           |
    2708.756     1305     992.1       51    SwPowerCap   |=====================           |
    2759.569     1305     992.1       51    SwPowerCap   |=====================           |
    2809.837     1305     992.1       51    SwPowerCap   |=====================           |
    2860.716     1305     992.1       51    SwPowerCap   |=====================           |
    2911.251     1305     992.0       51    SwPowerCap   |=====================           |
    2962.045     1305     992.0       51    SwPowerCap   |=====================           |
    3012.854     1305     992.5       52    SwPowerCap   |=====================           |
    3063.584     1305     992.5       52    SwPowerCap   |=====================           |
    3113.809     1327     992.7       51    SwPowerCap   |======================          |
    3164.601     1327     992.7       51    SwPowerCap   |======================          |
    3214.801     1305     991.6       51    SwPowerCap   |=====================           |
    3265.485     1305     991.6       51    SwPowerCap   |=====================           |
    3316.493     1327     991.7       51    SwPowerCap   |======================          |
    3367.270     1327     991.7       51    SwPowerCap   |======================          |
    3417.374     1305     991.4       51    SwPowerCap   |=====================           |
    3468.147     1305     991.4       51    SwPowerCap   |=====================           |
    3518.355     1327     991.7       51    SwPowerCap   |======================          |
    3569.204     1327     991.7       51    SwPowerCap   |======================          |
    3619.448     1305     992.1       51    SwPowerCap   |=====================           |
    3670.327     1305     992.1       51    SwPowerCap   |=====================           |
    3720.540     1305     991.9       52    SwPowerCap   |=====================           |
    3771.412     1305     991.9       52    SwPowerCap   |=====================           |
    3821.753     1305     991.9       51    SwPowerCap   |=====================           |
    3872.629     1305     991.9       51    SwPowerCap   |=====================           |
Average Runtime: 1562.65 us
Average Throughput: 1407.24 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 3855.443 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3846 J (avg 997.7 W over window)
SM Clock: avg 1260.7 MHz sd 167.5 MHz min 1155 MHz max 1965 MHz
Power: avg 889.0 W min 212.876 W max 1015.98 W
Temp: avg 49.7 C min 34 C max 53 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.180     1965     212.9       34          none   |================================|
      60.469     1965     212.9       34          none   |================================|
     111.548     1965     309.9       38          none   |================================|
     162.319     1965     309.9       38          none   |================================|
     212.381     1222     391.7       44    SwPowerCap   |====================            |
     263.128     1222     391.7       44    SwPowerCap   |====================            |
     313.338     1290     475.8       45    SwPowerCap   |=====================           |
     364.242     1290     475.8       45    SwPowerCap   |=====================           |
     414.424     1290     560.5       47    SwPowerCap   |=====================           |
     465.318     1290     560.5       47    SwPowerCap   |=====================           |
     515.655     1155     639.4       48    SwPowerCap   |===================             |
     566.532     1155     639.4       48    SwPowerCap   |===================             |
     616.845     1170     716.3       48    SwPowerCap   |===================             |
     667.748     1170     716.3       48    SwPowerCap   |===================             |
     717.978     1192     791.9       49    SwPowerCap   |===================             |
     768.856     1192     791.9       49    SwPowerCap   |===================             |
     818.960     1222     866.0       49    SwPowerCap   |====================            |
     869.901     1222     866.0       49    SwPowerCap   |====================            |
     919.995     1237     941.1       49    SwPowerCap   |====================            |
     970.821     1237     941.1       49    SwPowerCap   |====================            |
    1021.287     1237    1016.0       50    SwPowerCap   |====================            |
    1072.114     1237    1016.0       50    SwPowerCap   |====================            |
    1122.494     1230    1002.7       50    SwPowerCap   |====================            |
    1173.240     1230    1002.7       50    SwPowerCap   |====================            |
    1223.472     1207    1000.2       50    SwPowerCap   |====================            |
    1274.207     1207    1000.2       50    SwPowerCap   |====================            |
    1324.430     1215     996.5       50    SwPowerCap   |====================            |
    1375.250     1215     996.5       50    SwPowerCap   |====================            |
    1425.440     1222     991.9       50    SwPowerCap   |====================            |
    1476.340     1222     991.9       50    SwPowerCap   |====================            |
    1526.446     1222     991.4       51    SwPowerCap   |====================            |
    1577.419     1222     991.4       51    SwPowerCap   |====================            |
    1627.620     1215     994.5       51    SwPowerCap   |====================            |
    1678.556     1215     994.5       51    SwPowerCap   |====================            |
    1728.966     1222     994.8       51    SwPowerCap   |====================            |
    1779.915     1222     994.8       51    SwPowerCap   |====================            |
    1830.248     1215     994.8       51    SwPowerCap   |====================            |
    1881.205     1215     994.8       51    SwPowerCap   |====================            |
    1931.526     1207     994.6       51    SwPowerCap   |====================            |
    1982.427     1207     994.6       51    SwPowerCap   |====================            |
    2033.530     1222     994.2       51    SwPowerCap   |====================            |
    2084.344     1222     994.2       51    SwPowerCap   |====================            |
    2134.436     1222     994.4       51    SwPowerCap   |====================            |
    2185.208     1222     994.4       51    SwPowerCap   |====================            |
    2236.276     1230     994.7       51    SwPowerCap   |====================            |
    2287.048     1230     994.7       51    SwPowerCap   |====================            |
    2337.359     1215     994.5       51    SwPowerCap   |====================            |
    2388.013     1215     994.5       51    SwPowerCap   |====================            |
    2439.109     1222     994.2       51    SwPowerCap   |====================            |
    2489.923     1222     994.2       51    SwPowerCap   |====================            |
    2540.224     1222     993.8       52    SwPowerCap   |====================            |
    2590.973     1222     993.8       52    SwPowerCap   |====================            |
    2641.284     1222     993.9       52    SwPowerCap   |====================            |
    2692.106     1222     993.9       52    SwPowerCap   |====================            |
    2742.309     1230     994.3       52    SwPowerCap   |====================            |
    2793.233     1230     994.3       52    SwPowerCap   |====================            |
    2843.537     1222     994.2       52    SwPowerCap   |====================            |
    2894.463     1222     994.2       52    SwPowerCap   |====================            |
    2944.679     1222     994.4       52    SwPowerCap   |====================            |
    2995.546     1222     994.4       52    SwPowerCap   |====================            |
    3045.624     1207     994.4       52    SwPowerCap   |====================            |
    3096.503     1207     994.4       52    SwPowerCap   |====================            |
    3146.606     1230     994.2       52    SwPowerCap   |====================            |
    3197.469     1222     994.2       52    SwPowerCap   |====================            |
    3247.827     1222     993.9       52    SwPowerCap   |====================            |
    3298.710     1207     993.9       52    SwPowerCap   |====================            |
    3348.959     1207     994.4       52    SwPowerCap   |====================            |
    3399.665     1222     994.2       52    SwPowerCap   |====================            |
    3449.985     1222     994.2       52    SwPowerCap   |====================            |
    3500.723     1230     994.4       52    SwPowerCap   |====================            |
    3550.787     1230     994.4       52    SwPowerCap   |====================            |
    3601.532     1230     994.7       52    SwPowerCap   |====================            |
    3651.592     1230     994.7       52    SwPowerCap   |====================            |
    3702.407     1230     994.4       52    SwPowerCap   |====================            |
    3753.392     1230     994.4       52    SwPowerCap   |====================            |
    3804.213     1230     994.7       53    SwPowerCap   |====================            |
Average Runtime: 1550.88 us
Average Throughput: 1417.92 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 3879.867 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3865 J (avg 996.2 W over window)
SM Clock: avg 1332.4 MHz sd 76.4 MHz min 1260 MHz max 1965 MHz
Power: avg 902.3 W min 238.076 W max 1018.51 W
Temp: avg 55.8 C min 40 C max 58 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.277     1965     238.1       40          none   |================================|
     111.819     1320     331.6       49    SwPowerCap   |=====================           |
     161.957     1320     331.6       49    SwPowerCap   |=====================           |
     213.083     1380     402.6       50    SwPowerCap   |======================          |
     264.108     1380     402.6       50    SwPowerCap   |======================          |
     315.249     1380     502.5       52    SwPowerCap   |======================          |
     366.410     1380     502.5       52    SwPowerCap   |======================          |
     417.510     1372     585.1       53    SwPowerCap   |======================          |
     467.671     1372     585.1       53    SwPowerCap   |======================          |
     517.768     1260     657.1       54    SwPowerCap   |=====================           |
     568.910     1260     657.1       54    SwPowerCap   |=====================           |
     620.065     1320     728.1       53    SwPowerCap   |=====================           |
     671.169     1320     728.1       53    SwPowerCap   |=====================           |
     722.280     1290     800.3       55    SwPowerCap   |=====================           |
     773.257     1290     800.3       55    SwPowerCap   |=====================           |
     824.262     1290     872.8       55    SwPowerCap   |=====================           |
     875.166     1290     872.8       55    SwPowerCap   |=====================           |
     926.090     1327     946.4       55    SwPowerCap   |======================          |
     977.066     1327     946.4       55    SwPowerCap   |======================          |
    1027.663     1327    1018.5       56    SwPowerCap   |======================          |
    1078.753     1327    1018.5       56    SwPowerCap   |======================          |
    1129.850     1312    1005.5       56    SwPowerCap   |=====================           |
    1179.988     1312    1005.5       56    SwPowerCap   |=====================           |
    1231.028     1335    1002.5       56    SwPowerCap   |======================          |
    1282.098     1335    1002.5       56    SwPowerCap   |======================          |
    1333.109     1327     997.8       56    SwPowerCap   |======================          |
    1384.184     1327     997.8       56    SwPowerCap   |======================          |
    1435.300     1320     992.2       56    SwPowerCap   |=====================           |
    1486.273     1320     992.2       56    SwPowerCap   |=====================           |
    1537.383     1320     990.3       56    SwPowerCap   |=====================           |
    1588.380     1320     990.3       56    SwPowerCap   |=====================           |
    1639.331     1320     994.7       56    SwPowerCap   |=====================           |
    1690.431     1320     994.7       56    SwPowerCap   |=====================           |
    1741.482     1335     995.6       57    SwPowerCap   |======================          |
    1792.552     1335     995.6       57    SwPowerCap   |======================          |
    1843.575     1327     995.9       57    SwPowerCap   |======================          |
    1894.611     1327     995.9       57    SwPowerCap   |======================          |
    1945.612     1335     997.4       57    SwPowerCap   |======================          |
    1996.775     1335     997.4       57    SwPowerCap   |======================          |
    2047.720     1320     996.4       57    SwPowerCap   |=====================           |
    2098.762     1320     996.4       57    SwPowerCap   |=====================           |
    2149.018     1320     995.7       57    SwPowerCap   |=====================           |
    2200.075     1320     995.7       57    SwPowerCap   |=====================           |
    2250.191     1335     996.0       57    SwPowerCap   |======================          |
    2301.204     1335     996.0       57    SwPowerCap   |======================          |
    2352.311     1320     996.4       57    SwPowerCap   |=====================           |
    2403.252     1320     996.4       57    SwPowerCap   |=====================           |
    2454.377     1320     996.2       57    SwPowerCap   |=====================           |
    2505.330     1320     996.2       57    SwPowerCap   |=====================           |
    2556.286     1320     996.2       57    SwPowerCap   |=====================           |
    2608.252     1320     996.2       57    SwPowerCap   |=====================           |
    2659.324     1320     995.8       57    SwPowerCap   |=====================           |
    2710.219     1320     995.8       57    SwPowerCap   |=====================           |
    2761.236     1320     995.0       57    SwPowerCap   |=====================           |
    2812.145     1312     995.0       57    SwPowerCap   |=====================           |
    2863.250     1312     994.6       57    SwPowerCap   |=====================           |
    2914.259     1320     993.6       57    SwPowerCap   |=====================           |
    2965.336     1320     993.6       57    SwPowerCap   |=====================           |
    3015.816     1320     993.2       58    SwPowerCap   |=====================           |
    3066.868     1320     993.2       58    SwPowerCap   |=====================           |
    3117.024     1320     993.6       58    SwPowerCap   |=====================           |
    3167.319     1320     993.6       58    SwPowerCap   |=====================           |
    3218.442     1327     993.1       58    SwPowerCap   |======================          |
    3268.717     1327     993.1       58    SwPowerCap   |======================          |
    3319.881     1320     992.7       58    SwPowerCap   |=====================           |
    3370.014     1320     992.7       58    SwPowerCap   |=====================           |
    3421.178     1320     992.8       58    SwPowerCap   |=====================           |
    3472.224     1320     992.8       58    SwPowerCap   |=====================           |
    3522.329     1320     993.2       58    SwPowerCap   |=====================           |
    3573.373     1320     993.2       58    SwPowerCap   |=====================           |
    3624.423     1320     993.2       58    SwPowerCap   |=====================           |
    3675.368     1320     993.2       58    SwPowerCap   |=====================           |
    3726.310     1327     993.0       58    SwPowerCap   |======================          |
    3777.371     1327     993.0       58    SwPowerCap   |======================          |
    3828.369     1327     992.6       58    SwPowerCap   |======================          |
Average Runtime: 1548.18 us
Average Throughput: 1420.39 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 3982.297 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3881 J (avg 974.6 W over window)
SM Clock: avg 1326.8 MHz sd 153.4 MHz min 1155 MHz max 1965 MHz
Power: avg 892.4 W min 244.857 W max 1004.98 W
Temp: avg 58.0 C min 42 C max 61 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.676     1965     244.9       42          none   |================================|
      55.791     1965     244.9       42          none   |================================|
     106.951     1965     300.7       51          none   |================================|
     158.074     1965     300.7       51          none   |================================|
     209.257     1200     386.3       53    SwPowerCap   |====================            |
     260.373     1237     386.3       53    SwPowerCap   |====================            |
     310.544     1237     466.0       54    SwPowerCap   |====================            |
     361.714     1320     544.0       54    SwPowerCap   |=====================           |
     411.934     1320     544.0       55    SwPowerCap   |=====================           |
     463.096     1305     620.4       56    SwPowerCap   |=====================           |
     514.154     1305     620.4       56    SwPowerCap   |=====================           |
     564.299     1155     689.3       56    SwPowerCap   |===================             |
     615.422     1155     689.3       56    SwPowerCap   |===================             |
     666.449     1312     761.9       57    SwPowerCap   |=====================           |
     717.518     1312     761.9       57    SwPowerCap   |=====================           |
     768.502     1312     832.4       57    SwPowerCap   |=====================           |
     819.621     1312     832.4       57    SwPowerCap   |=====================           |
     870.623     1327     904.8       58    SwPowerCap   |======================          |
     921.700     1327     904.8       58    SwPowerCap   |======================          |
     972.742     1282     978.4       58    SwPowerCap   |=====================           |
    1023.808     1282     978.4       58    SwPowerCap   |=====================           |
    1074.857     1297    1005.0       58    SwPowerCap   |=====================           |
    1125.838     1297    1005.0       58    SwPowerCap   |=====================           |
    1176.918     1267     998.6       58    SwPowerCap   |=====================           |
    1227.955     1267     998.6       58    SwPowerCap   |=====================           |
    1278.994     1282     996.2       58    SwPowerCap   |=====================           |
    1329.935     1282     996.2       58    SwPowerCap   |=====================           |
    1381.038     1335     989.1       59    SwPowerCap   |======================          |
    1432.214     1335     989.1       59    SwPowerCap   |======================          |
    1483.268     1260     985.4       58    SwPowerCap   |=====================           |
    1534.383     1260     985.4       58    SwPowerCap   |=====================           |
    1585.326     1252     987.6       58    SwPowerCap   |====================            |
    1636.396     1252     987.6       58    SwPowerCap   |====================            |
    1687.459     1282     990.4       59    SwPowerCap   |=====================           |
    1738.452     1282     990.4       59    SwPowerCap   |=====================           |
    1789.430     1357     993.5       59    SwPowerCap   |======================          |
    1840.436     1357     993.5       59    SwPowerCap   |======================          |
    1891.552     1252     998.1       59    SwPowerCap   |====================            |
    1942.445     1252     998.1       59    SwPowerCap   |====================            |
    1993.589     1342     996.0       59    SwPowerCap   |======================          |
    2044.628     1342     996.0       59    SwPowerCap   |======================          |
    2095.751     1305     993.6       59    SwPowerCap   |=====================           |
    2146.887     1305     993.6       59    SwPowerCap   |=====================           |
    2197.963     1320     992.2       59    SwPowerCap   |=====================           |
    2249.046     1320     992.2       59    SwPowerCap   |=====================           |
    2299.984     1282     992.5       59    SwPowerCap   |=====================           |
    2350.935     1282     992.5       59    SwPowerCap   |=====================           |
    2401.941     1252     992.6       59    SwPowerCap   |====================            |
    2452.773     1252     992.6       59    SwPowerCap   |====================            |
    2503.594     1290     993.2       60    SwPowerCap   |=====================           |
    2554.373     1290     993.2       60    SwPowerCap   |=====================           |
    2605.264     1252     995.7       59    SwPowerCap   |====================            |
    2656.048     1252     995.7       59    SwPowerCap   |====================            |
    2706.990     1312     993.0       60    SwPowerCap   |=====================           |
    2757.955     1312     993.0       60    SwPowerCap   |=====================           |
    2808.962     1282     992.7       59    SwPowerCap   |=====================           |
    2859.999     1282     992.7       59    SwPowerCap   |=====================           |
    2911.084     1290     988.5       60    SwPowerCap   |=====================           |
    2962.128     1297     988.5       60    SwPowerCap   |=====================           |
    3012.279     1297     990.9       60    SwPowerCap   |=====================           |
    3063.443     1335     991.1       60    SwPowerCap   |======================          |
    3114.505     1335     991.1       60    SwPowerCap   |======================          |
    3165.608     1327     995.2       60    SwPowerCap   |======================          |
    3216.573     1327     995.2       60    SwPowerCap   |======================          |
    3267.519     1252     993.9       60    SwPowerCap   |====================            |
    3318.435     1252     993.9       60    SwPowerCap   |====================            |
    3369.410     1312     996.2       60    SwPowerCap   |=====================           |
    3420.436     1312     996.2       60    SwPowerCap   |=====================           |
    3471.423     1290     993.3       60    SwPowerCap   |=====================           |
    3522.447     1290     993.3       60    SwPowerCap   |=====================           |
    3573.485     1282     992.5       60    SwPowerCap   |=====================           |
    3624.578     1282     992.5       60    SwPowerCap   |=====================           |
    3675.686     1312     994.8       60    SwPowerCap   |=====================           |
    3726.757     1312     994.8       60    SwPowerCap   |=====================           |
    3777.773     1357     990.4       61    SwPowerCap   |======================          |
    3828.778     1357     990.4       61    SwPowerCap   |======================          |
    3879.861     1335     991.9       61    SwPowerCap   |======================          |
    3930.855     1335     991.9       61    SwPowerCap   |======================          |
Average Runtime: 1585.08 us
Average Throughput: 1387.33 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 3922.905 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3888 J (avg 991.2 W over window)
SM Clock: avg 1347.6 MHz sd 105.2 MHz min 1237 MHz max 1965 MHz
Power: avg 888.0 W min 245.517 W max 1001.73 W
Temp: avg 50.1 C min 34 C max 53 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.443     1965     245.5       34          none   |================================|
      62.979     1965     245.5       34          none   |================================|
     114.113     1417     293.5       44          none   |=======================         |
     164.671     1417     293.5       44          none   |=======================         |
     215.771     1342     372.6       45    SwPowerCap   |======================          |
     266.413     1365     372.6       45    SwPowerCap   |======================          |
     317.455     1365     450.1       47    SwPowerCap   |======================          |
     368.053     1380     530.7       47    SwPowerCap   |======================          |
     419.035     1380     530.7       48    SwPowerCap   |======================          |
     469.445     1350     622.4       49    SwPowerCap   |======================          |
     520.332     1350     622.4       49    SwPowerCap   |======================          |
     570.701     1237     678.2       48    SwPowerCap   |====================            |
     621.658     1237     678.2       48    SwPowerCap   |====================            |
     672.059     1342     752.1       49    SwPowerCap   |======================          |
     723.221     1342     752.1       49    SwPowerCap   |======================          |
     773.640     1290     824.8       49    SwPowerCap   |=====================           |
     824.603     1290     824.8       49    SwPowerCap   |=====================           |
     875.196     1365     913.9       50    SwPowerCap   |======================          |
     926.237     1365     913.9       50    SwPowerCap   |======================          |
     976.798     1320     990.1       50    SwPowerCap   |=====================           |
    1027.691     1320     990.1       50    SwPowerCap   |=====================           |
    1078.192     1350    1001.7       50    SwPowerCap   |======================          |
    1129.229     1350    1001.7       50    SwPowerCap   |======================          |
    1179.871     1312     998.3       50    SwPowerCap   |=====================           |
    1230.905     1312     998.3       50    SwPowerCap   |=====================           |
    1281.500     1320     994.2       50    SwPowerCap   |=====================           |
    1332.524     1320     994.2       50    SwPowerCap   |=====================           |
    1383.025     1350     989.7       51    SwPowerCap   |======================          |
    1433.905     1350     989.7       51    SwPowerCap   |======================          |
    1484.324     1320     984.1       51    SwPowerCap   |=====================           |
    1535.210     1320     984.1       51    SwPowerCap   |=====================           |
    1585.611     1312     989.5       51    SwPowerCap   |=====================           |
    1636.507     1312     989.5       51    SwPowerCap   |=====================           |
    1687.162     1335     988.9       51    SwPowerCap   |======================          |
    1738.115     1335     988.9       51    SwPowerCap   |======================          |
    1788.710     1357     989.4       51    SwPowerCap   |======================          |
    1839.721     1357     989.4       51    SwPowerCap   |======================          |
    1890.290     1342     990.7       51    SwPowerCap   |======================          |
    1941.375     1342     990.7       51    SwPowerCap   |======================          |
    1991.963     1335     988.7       51    SwPowerCap   |======================          |
    2042.584     1335     988.7       51    SwPowerCap   |======================          |
    2093.128     1290     988.9       51    SwPowerCap   |=====================           |
    2144.120     1290     988.9       51    SwPowerCap   |=====================           |
    2194.634     1350     987.6       52    SwPowerCap   |======================          |
    2245.541     1350     987.6       52    SwPowerCap   |======================          |
    2296.186     1312     989.3       51    SwPowerCap   |=====================           |
    2347.226     1312     989.3       51    SwPowerCap   |=====================           |
    2397.708     1320     988.0       51    SwPowerCap   |=====================           |
    2448.665     1320     988.0       51    SwPowerCap   |=====================           |
    2499.145     1312     989.7       52    SwPowerCap   |=====================           |
    2550.056     1312     989.7       52    SwPowerCap   |=====================           |
    2600.265     1290     988.3       51    SwPowerCap   |=====================           |
    2651.281     1290     988.3       51    SwPowerCap   |=====================           |
    2702.018     1312     990.4       52    SwPowerCap   |=====================           |
    2753.136     1312     990.4       52    SwPowerCap   |=====================           |
    2803.838     1365     991.1       52    SwPowerCap   |======================          |
    2854.864     1365     991.1       52    SwPowerCap   |======================          |
    2905.487     1320     990.4       52    SwPowerCap   |=====================           |
    2956.526     1320     990.4       52    SwPowerCap   |=====================           |
    3007.538     1320     988.5       52    SwPowerCap   |=====================           |
    3058.617     1320     988.5       52    SwPowerCap   |=====================           |
    3109.195     1350     991.2       52    SwPowerCap   |======================          |
    3160.198     1350     991.2       52    SwPowerCap   |======================          |
    3210.694     1312     991.4       52    SwPowerCap   |=====================           |
    3261.658     1312     991.4       52    SwPowerCap   |=====================           |
    3312.260     1350     991.8       52    SwPowerCap   |======================          |
    3363.196     1350     991.8       52    SwPowerCap   |======================          |
    3413.722     1335     991.9       52    SwPowerCap   |======================          |
    3464.621     1335     991.9       52    SwPowerCap   |======================          |
    3515.904     1320     991.6       52    SwPowerCap   |=====================           |
    3566.813     1320     991.6       52    SwPowerCap   |=====================           |
    3617.969     1320     991.1       52    SwPowerCap   |=====================           |
    3668.891     1350     991.1       52    SwPowerCap   |======================          |
    3719.169     1350     989.9       53    SwPowerCap   |======================          |
    3770.065     1305     991.6       52    SwPowerCap   |=====================           |
    3820.455     1305     991.6       52    SwPowerCap   |=====================           |
    3871.522     1350     991.6       53    SwPowerCap   |======================          |
Average Runtime: 1555.65 us
Average Throughput: 1413.57 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 3919.785 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3912 J (avg 998.2 W over window)
SM Clock: avg 1358.0 MHz sd 143.2 MHz min 1237 MHz max 1965 MHz
Power: avg 885.8 W min 219.071 W max 1008.6 W
Temp: avg 48.3 C min 33 C max 51 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.328     1965     219.1       33          none   |================================|
      61.189     1965     219.1       33          none   |================================|
     111.406     1957     299.1       33          none   |================================|
     162.302     1957     299.1       33          none   |================================|
     212.797     1387     380.8       43    SwPowerCap   |=======================         |
     263.556     1387     380.8       43    SwPowerCap   |=======================         |
     313.790     1372     466.1       45    SwPowerCap   |======================          |
     364.461     1372     466.1       45    SwPowerCap   |======================          |
     414.661     1387     549.7       47    SwPowerCap   |=======================         |
     465.409     1387     549.7       47    SwPowerCap   |=======================         |
     515.845     1237     630.5       48    SwPowerCap   |====================            |
     566.582     1237     630.5       48    SwPowerCap   |====================            |
     616.687     1327     703.7       47    SwPowerCap   |======================          |
     667.606     1327     703.7       47    SwPowerCap   |======================          |
     717.842     1305     776.7       48    SwPowerCap   |=====================           |
     768.715     1305     776.7       48    SwPowerCap   |=====================           |
     819.047     1320     850.0       48    SwPowerCap   |=====================           |
     870.013     1320     850.0       48    SwPowerCap   |=====================           |
     920.360     1320     925.2       48    SwPowerCap   |=====================           |
     971.305     1320     925.2       48    SwPowerCap   |=====================           |
    1021.891     1350     999.8       49    SwPowerCap   |======================          |
    1072.850     1350     999.8       49    SwPowerCap   |======================          |
    1123.075     1305    1008.6       49    SwPowerCap   |=====================           |
    1174.029     1305    1008.6       49    SwPowerCap   |=====================           |
    1225.298     1305     999.2       49    SwPowerCap   |=====================           |
    1276.263     1305     999.2       49    SwPowerCap   |=====================           |
    1326.396     1320     992.9       49    SwPowerCap   |=====================           |
    1376.509     1320     992.9       49    SwPowerCap   |=====================           |
    1426.627     1335     989.3       49    SwPowerCap   |======================          |
    1477.624     1335     989.3       49    SwPowerCap   |======================          |
    1528.712     1320     987.4       49    SwPowerCap   |=====================           |
    1579.816     1320     987.4       49    SwPowerCap   |=====================           |
    1630.723     1320     994.7       49    SwPowerCap   |=====================           |
    1681.840     1335     994.7       49    SwPowerCap   |======================          |
    1732.915     1335     997.1       50    SwPowerCap   |======================          |
    1784.074     1342     996.6       49    SwPowerCap   |======================          |
    1835.138     1342     996.6       49    SwPowerCap   |======================          |
    1886.175     1320     996.8       50    SwPowerCap   |=====================           |
    1937.164     1320     996.8       50    SwPowerCap   |=====================           |
    1988.148     1320     995.6       50    SwPowerCap   |=====================           |
    2038.703     1320     995.6       50    SwPowerCap   |=====================           |
    2089.710     1335     994.5       50    SwPowerCap   |======================          |
    2140.840     1335     994.5       50    SwPowerCap   |======================          |
    2192.023     1320     995.0       50    SwPowerCap   |=====================           |
    2242.969     1320     995.0       50    SwPowerCap   |=====================           |
    2294.118     1305     996.3       50    SwPowerCap   |=====================           |
    2345.095     1305     996.3       50    SwPowerCap   |=====================           |
    2396.201     1320     995.2       50    SwPowerCap   |=====================           |
    2447.251     1320     995.2       50    SwPowerCap   |=====================           |
    2498.321     1320     993.0       50    SwPowerCap   |=====================           |
    2549.402     1320     993.0       50    SwPowerCap   |=====================           |
    2600.390     1320     992.4       50    SwPowerCap   |=====================           |
    2651.481     1320     992.4       50    SwPowerCap   |=====================           |
    2702.519     1335     991.6       50    SwPowerCap   |======================          |
    2753.545     1335     991.6       50    SwPowerCap   |======================          |
    2804.710     1312     991.9       50    SwPowerCap   |=====================           |
    2855.515     1312     991.9       50    SwPowerCap   |=====================           |
    2905.645     1335     989.3       50    SwPowerCap   |======================          |
    2956.632     1335     989.3       50    SwPowerCap   |======================          |
    3007.652     1312     990.0       50    SwPowerCap   |=====================           |
    3058.605     1312     990.0       50    SwPowerCap   |=====================           |
    3108.781     1320     989.5       50    SwPowerCap   |=====================           |
    3159.661     1320     989.5       50    SwPowerCap   |=====================           |
    3210.152     1335     990.0       50    SwPowerCap   |======================          |
    3261.064     1335     990.0       50    SwPowerCap   |======================          |
    3311.323     1305     988.5       50    SwPowerCap   |=====================           |
    3362.253     1305     988.5       50    SwPowerCap   |=====================           |
    3412.682     1342     989.0       50    SwPowerCap   |======================          |
    3463.578     1342     989.0       50    SwPowerCap   |======================          |
    3514.054     1335     989.4       51    SwPowerCap   |======================          |
    3564.974     1335     989.4       51    SwPowerCap   |======================          |
    3615.310     1312     989.1       50    SwPowerCap   |=====================           |
    3666.187     1312     989.1       50    SwPowerCap   |=====================           |
    3716.362     1312     989.2       51    SwPowerCap   |=====================           |
    3767.186     1312     989.2       51    SwPowerCap   |=====================           |
    3817.471     1320     990.6       51    SwPowerCap   |=====================           |
    3868.253     1320     990.6       51    SwPowerCap   |=====================           |
Average Runtime: 1564.58 us
Average Throughput: 1405.5 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 3866.318 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3825 J (avg 989.4 W over window)
SM Clock: avg 1361.8 MHz sd 147.9 MHz min 1237 MHz max 1965 MHz
Power: avg 885.3 W min 240.105 W max 1014.24 W
Temp: avg 55.3 C min 40 C max 58 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.632     1965     240.1       40          none   |================================|
      53.812     1965     260.2       40          none   |================================|
     104.911     1965     260.2       40          none   |================================|
     155.914     1822     364.5       51    SwPowerCap   |==============================  |
     207.023     1822     364.5       51    SwPowerCap   |==============================  |
     257.971     1305     436.6       50    SwPowerCap   |=====================           |
     308.921     1305     436.6       50    SwPowerCap   |=====================           |
     359.906     1402     512.8       52    SwPowerCap   |=======================         |
     410.923     1402     512.8       52    SwPowerCap   |=======================         |
     461.989     1372     588.0       53    SwPowerCap   |======================          |
     512.940     1372     588.0       53    SwPowerCap   |======================          |
     564.048     1237     662.3       54    SwPowerCap   |====================            |
     615.165     1237     662.3       54    SwPowerCap   |====================            |
     666.249     1335     734.1       54    SwPowerCap   |======================          |
     717.355     1335     734.1       54    SwPowerCap   |======================          |
     768.500     1305     806.9       54    SwPowerCap   |=====================           |
     819.593     1305     806.9       54    SwPowerCap   |=====================           |
     870.732     1327     878.3       55    SwPowerCap   |======================          |
     921.677     1327     878.3       55    SwPowerCap   |======================          |
     972.697     1320     952.4       55    SwPowerCap   |=====================           |
    1023.756     1327     952.4       55    SwPowerCap   |======================          |
    1074.798     1327    1014.2       55    SwPowerCap   |======================          |
    1125.791     1320     994.2       56    SwPowerCap   |=====================           |
    1176.880     1320     994.2       56    SwPowerCap   |=====================           |
    1227.937     1320     999.8       56    SwPowerCap   |=====================           |
    1278.975     1320     999.8       56    SwPowerCap   |=====================           |
    1330.022     1297     995.4       56    SwPowerCap   |=====================           |
    1381.093     1297     995.4       56    SwPowerCap   |=====================           |
    1432.113     1320     992.8       56    SwPowerCap   |=====================           |
    1483.161     1320     992.8       56    SwPowerCap   |=====================           |
    1534.095     1327     990.8       56    SwPowerCap   |======================          |
    1585.036     1327     990.8       56    SwPowerCap   |======================          |
    1635.985     1342     993.4       56    SwPowerCap   |======================          |
    1686.807     1342     993.4       56    SwPowerCap   |======================          |
    1737.759     1335     994.3       56    SwPowerCap   |======================          |
    1788.552     1335     994.3       56    SwPowerCap   |======================          |
    1839.602     1320     995.5       56    SwPowerCap   |=====================           |
    1890.617     1320     995.5       56    SwPowerCap   |=====================           |
    1940.760     1297     994.2       56    SwPowerCap   |=====================           |
    1991.619     1297     994.2       56    SwPowerCap   |=====================           |
    2042.242     1327     994.3       57    SwPowerCap   |======================          |
    2093.073     1327     994.3       57    SwPowerCap   |======================          |
    2143.334     1335     991.7       57    SwPowerCap   |======================          |
    2194.211     1335     991.7       57    SwPowerCap   |======================          |
    2245.361     1327     993.4       57    SwPowerCap   |======================          |
    2296.286     1327     993.4       57    SwPowerCap   |======================          |
    2346.422     1335     992.8       57    SwPowerCap   |======================          |
    2397.282     1335     992.8       57    SwPowerCap   |======================          |
    2447.453     1327     994.4       57    SwPowerCap   |======================          |
    2498.385     1327     994.4       57    SwPowerCap   |======================          |
    2548.580     1320     992.9       57    SwPowerCap   |=====================           |
    2599.414     1320     992.9       57    SwPowerCap   |=====================           |
    2649.742     1297     992.3       57    SwPowerCap   |=====================           |
    2700.518     1297     992.3       57    SwPowerCap   |=====================           |
    2750.798     1320     991.3       57    SwPowerCap   |=====================           |
    2801.562     1320     991.3       57    SwPowerCap   |=====================           |
    2851.869     1327     991.3       57    SwPowerCap   |======================          |
    2902.751     1327     991.3       57    SwPowerCap   |======================          |
    2952.999     1327     992.6       57    SwPowerCap   |======================          |
    3003.806     1327     992.6       57    SwPowerCap   |======================          |
    3054.922     1327     992.9       57    SwPowerCap   |======================          |
    3105.732     1327     992.9       57    SwPowerCap   |======================          |
    3156.841     1320     993.1       57    SwPowerCap   |=====================           |
    3207.693     1320     993.1       57    SwPowerCap   |=====================           |
    3258.799     1320     992.5       57    SwPowerCap   |=====================           |
    3309.592     1320     992.5       57    SwPowerCap   |=====================           |
    3359.738     1297     991.9       58    SwPowerCap   |=====================           |
    3410.660     1297     991.9       58    SwPowerCap   |=====================           |
    3461.041     1327     991.6       58    SwPowerCap   |======================          |
    3511.897     1327     991.6       58    SwPowerCap   |======================          |
    3562.379     1327     992.2       58    SwPowerCap   |======================          |
    3613.242     1327     992.2       58    SwPowerCap   |======================          |
    3663.476     1327     992.2       58    SwPowerCap   |======================          |
    3714.341     1327     992.2       58    SwPowerCap   |======================          |
    3764.738     1342     992.6       58    SwPowerCap   |======================          |
    3815.681     1342     992.6       58    SwPowerCap   |======================          |
Average Runtime: 1548.29 us
Average Throughput: 1420.3 TFLOP/s
```

```
Shape: 16384 * 4096 * 16384
Allocated device memory
Initialized device memory
Window: 3922.332 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3868 J (avg 986.3 W over window)
SM Clock: avg 1334.1 MHz sd 131.4 MHz min 1237 MHz max 1965 MHz
Power: avg 882.5 W min 228.983 W max 1009.01 W
Temp: avg 47.7 C min 32 C max 51 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.647     1965     229.0       32          none   |================================|
      55.082     1965     251.1       33          none   |================================|
     106.155     1965     251.1       33          none   |================================|
     157.107     1365     338.1       41    SwPowerCap   |======================          |
     208.191     1365     338.1       41    SwPowerCap   |======================          |
     259.085     1372     426.0       43    SwPowerCap   |======================          |
     309.209     1372     426.0       43    SwPowerCap   |======================          |
     360.064     1380     509.3       44    SwPowerCap   |======================          |
     411.200     1380     509.3       44    SwPowerCap   |======================          |
     462.082     1335     597.9       46    SwPowerCap   |======================          |
     513.222     1335     597.9       46    SwPowerCap   |======================          |
     564.149     1275     657.6       46    SwPowerCap   |=====================           |
     615.245     1275     657.6       46    SwPowerCap   |=====================           |
     666.090     1237     726.0       46    SwPowerCap   |====================            |
     717.160     1237     726.0       46    SwPowerCap   |====================            |
     768.087     1275     800.7       47    SwPowerCap   |=====================           |
     819.151     1275     800.7       47    SwPowerCap   |=====================           |
     869.973     1335     877.2       47    SwPowerCap   |======================          |
     921.086     1335     877.2       47    SwPowerCap   |======================          |
     971.936     1305     950.6       47    SwPowerCap   |=====================           |
    1022.616     1305     950.6       47    SwPowerCap   |=====================           |
    1073.486     1305    1009.0       48    SwPowerCap   |=====================           |
    1124.622     1305    1009.0       48    SwPowerCap   |=====================           |
    1175.507     1327     999.1       48    SwPowerCap   |======================          |
    1225.619     1327     999.1       48    SwPowerCap   |======================          |
    1276.483     1290     993.9       48    SwPowerCap   |=====================           |
    1327.615     1290     993.9       48    SwPowerCap   |=====================           |
    1378.476     1297     989.1       48    SwPowerCap   |=====================           |
    1429.605     1297     989.1       48    SwPowerCap   |=====================           |
    1480.480     1335     984.0       48    SwPowerCap   |======================          |
    1531.630     1335     984.0       48    SwPowerCap   |======================          |
    1582.512     1282     985.9       49    SwPowerCap   |=====================           |
    1633.622     1282     985.9       49    SwPowerCap   |=====================           |
    1684.541     1305     989.1       49    SwPowerCap   |=====================           |
    1735.567     1305     989.1       49    SwPowerCap   |=====================           |
    1786.408     1342     991.5       49    SwPowerCap   |======================          |
    1837.482     1275     991.5       49    SwPowerCap   |=====================           |
    1888.392     1275     990.0       49    SwPowerCap   |=====================           |
    1938.583     1305     988.5       49    SwPowerCap   |=====================           |
    1989.455     1305     988.5       49    SwPowerCap   |=====================           |
    2039.886     1327     989.0       49    SwPowerCap   |======================          |
    2090.661     1327     989.0       49    SwPowerCap   |======================          |
    2141.690     1252     990.4       49    SwPowerCap   |====================            |
    2192.500     1252     990.4       49    SwPowerCap   |====================            |
    2243.561     1305     989.9       49    SwPowerCap   |=====================           |
    2294.328     1305     989.9       49    SwPowerCap   |=====================           |
    2345.363     1305     989.9       50    SwPowerCap   |=====================           |
    2396.122     1305     989.9       50    SwPowerCap   |=====================           |
    2447.147     1327     989.1       49    SwPowerCap   |======================          |
    2497.956     1327     989.1       49    SwPowerCap   |======================          |
    2548.958     1260     988.5       49    SwPowerCap   |=====================           |
    2599.737     1260     988.5       49    SwPowerCap   |=====================           |
    2650.626     1245     988.6       50    SwPowerCap   |====================            |
    2701.365     1245     988.6       50    SwPowerCap   |====================            |
    2752.274     1335     987.4       49    SwPowerCap   |======================          |
    2803.049     1335     987.4       49    SwPowerCap   |======================          |
    2853.965     1305     987.9       50    SwPowerCap   |=====================           |
    2904.762     1305     987.9       50    SwPowerCap   |=====================           |
    2955.840     1320     989.6       50    SwPowerCap   |=====================           |
    3006.824     1320     989.6       50    SwPowerCap   |=====================           |
    3057.848     1320     989.4       50    SwPowerCap   |=====================           |
    3108.608     1320     989.4       50    SwPowerCap   |=====================           |
    3159.595     1335     987.9       50    SwPowerCap   |======================          |
    3210.353     1335     987.9       50    SwPowerCap   |======================          |
    3261.323     1305     987.6       50    SwPowerCap   |=====================           |
    3312.096     1305     987.6       50    SwPowerCap   |=====================           |
    3362.909     1342     989.0       50    SwPowerCap   |======================          |
    3413.682     1342     989.0       50    SwPowerCap   |======================          |
    3464.456     1245     990.7       51    SwPowerCap   |====================            |
    3515.225     1245     990.7       51    SwPowerCap   |====================            |
    3565.977     1342     991.4       50    SwPowerCap   |======================          |
    3616.875     1342     991.4       50    SwPowerCap   |======================          |
    3667.600     1320     990.9       50    SwPowerCap   |=====================           |
    3718.551     1320     990.9       50    SwPowerCap   |=====================           |
    3769.308     1305     990.4       50    SwPowerCap   |=====================           |
    3820.346     1305     990.4       50    SwPowerCap   |=====================           |
    3871.084     1297     990.9       50    SwPowerCap   |=====================           |
Average Runtime: 1559.66 us
Average Throughput: 1409.94 TFLOP/s
```

</details>

### 8192x16384x4096

<details>
<summary>10 runs</summary>

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3811.032 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3764 J (avg 987.8 W over window)
SM Clock: avg 1348.6 MHz sd 107.8 MHz min 1282 MHz max 1965 MHz
Power: avg 887.1 W min 253.31 W max 1006.87 W
Temp: avg 52.2 C min 37 C max 54 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.273     1965     253.3       37          none   |================================|
      69.435     1965     253.3       37          none   |================================|
     120.331     1500     313.2       44    SwPowerCap   |========================        |
     171.062     1500     313.2       44    SwPowerCap   |========================        |
     221.979     1335     407.2       47    SwPowerCap   |======================          |
     272.863     1335     407.2       47    SwPowerCap   |======================          |
     323.858     1372     485.7       49    SwPowerCap   |======================          |
     374.766     1372     485.7       49    SwPowerCap   |======================          |
     425.749     1372     562.9       51    SwPowerCap   |======================          |
     476.697     1372     562.9       51    SwPowerCap   |======================          |
     527.678     1380     641.6       51    SwPowerCap   |======================          |
     579.576     1380     641.6       51    SwPowerCap   |======================          |
     630.600     1282     712.1       52    SwPowerCap   |=====================           |
     681.563     1282     712.1       52    SwPowerCap   |=====================           |
     739.636     1312     783.5       52    SwPowerCap   |=====================           |
     790.536     1320     783.5       52    SwPowerCap   |=====================           |
     846.391     1320     855.6       52    SwPowerCap   |=====================           |
     897.446     1320     930.1       52    SwPowerCap   |=====================           |
     949.353     1320     930.1       52    SwPowerCap   |=====================           |
    1000.217     1327    1004.4       53    SwPowerCap   |======================          |
    1051.133     1327    1004.4       53    SwPowerCap   |======================          |
    1103.015     1320    1006.9       53    SwPowerCap   |=====================           |
    1154.775     1320    1006.9       53    SwPowerCap   |=====================           |
    1205.419     1327    1003.1       53    SwPowerCap   |======================          |
    1256.170     1327    1003.1       53    SwPowerCap   |======================          |
    1306.890     1320     999.1       53    SwPowerCap   |=====================           |
    1357.639     1320     999.1       53    SwPowerCap   |=====================           |
    1408.490     1335     994.3       53    SwPowerCap   |======================          |
    1459.345     1335     994.3       53    SwPowerCap   |======================          |
    1510.184     1312     990.9       53    SwPowerCap   |=====================           |
    1561.026     1312     990.9       53    SwPowerCap   |=====================           |
    1611.845     1320     989.3       53    SwPowerCap   |=====================           |
    1662.585     1320     989.3       53    SwPowerCap   |=====================           |
    1713.376     1320     992.3       53    SwPowerCap   |=====================           |
    1764.234     1320     992.3       53    SwPowerCap   |=====================           |
    1815.071     1320     991.9       53    SwPowerCap   |=====================           |
    1865.859     1320     991.9       53    SwPowerCap   |=====================           |
    1916.666     1320     990.9       53    SwPowerCap   |=====================           |
    1967.395     1320     990.9       53    SwPowerCap   |=====================           |
    2018.154     1320     990.8       53    SwPowerCap   |=====================           |
    2068.777     1320     990.8       53    SwPowerCap   |=====================           |
    2119.489     1320     989.9       53    SwPowerCap   |=====================           |
    2170.176     1320     989.9       53    SwPowerCap   |=====================           |
    2220.857     1320     990.1       53    SwPowerCap   |=====================           |
    2271.748     1320     990.1       53    SwPowerCap   |=====================           |
    2322.507     1320     989.8       53    SwPowerCap   |=====================           |
    2373.302     1320     989.8       53    SwPowerCap   |=====================           |
    2424.096     1327     991.0       54    SwPowerCap   |======================          |
    2474.937     1327     991.0       54    SwPowerCap   |======================          |
    2525.741     1320     989.2       53    SwPowerCap   |=====================           |
    2576.420     1320     989.2       53    SwPowerCap   |=====================           |
    2627.208     1327     990.3       54    SwPowerCap   |======================          |
    2679.009     1327     990.3       54    SwPowerCap   |======================          |
    2729.889     1327     990.4       54    SwPowerCap   |======================          |
    2780.656     1327     990.4       54    SwPowerCap   |======================          |
    2840.636     1327     991.2       54    SwPowerCap   |======================          |
    2892.512     1335     991.2       54    SwPowerCap   |======================          |
    2943.434     1335     991.5       54    SwPowerCap   |======================          |
    2994.300     1320     991.5       54    SwPowerCap   |=====================           |
    3046.133     1320     991.6       54    SwPowerCap   |=====================           |
    3096.933     1327     991.6       54    SwPowerCap   |======================          |
    3148.689     1327     991.6       54    SwPowerCap   |======================          |
    3199.484     1320     992.0       54    SwPowerCap   |=====================           |
    3250.372     1320     992.0       54    SwPowerCap   |=====================           |
    3301.244     1320     992.1       54    SwPowerCap   |=====================           |
    3352.207     1320     992.1       54    SwPowerCap   |=====================           |
    3403.104     1320     991.7       54    SwPowerCap   |=====================           |
    3453.925     1320     991.7       54    SwPowerCap   |=====================           |
    3504.969     1327     991.5       54    SwPowerCap   |======================          |
    3555.927     1327     991.5       54    SwPowerCap   |======================          |
    3606.931     1335     992.7       54    SwPowerCap   |======================          |
    3657.843     1335     992.7       54    SwPowerCap   |======================          |
    3708.847     1327     992.6       54    SwPowerCap   |======================          |
    3759.852     1327     992.6       54    SwPowerCap   |======================          |
Average Runtime: 766.059 us
Average Throughput: 1435.28 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 4020.086 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4021 J (avg 1000.4 W over window)
SM Clock: avg 1204.4 MHz sd 155.5 MHz min 1117 MHz max 1965 MHz
Power: avg 892.7 W min 261.818 W max 1016.28 W
Temp: avg 50.7 C min 36 C max 54 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.267     1965     261.8       36          none   |================================|
      51.712     1965     275.6       36          none   |================================|
     102.442     1965     275.6       36          none   |================================|
     153.405     1305     365.7       44    SwPowerCap   |=====================           |
     204.088     1305     365.7       44    SwPowerCap   |=====================           |
     255.079     1192     439.1       45    SwPowerCap   |===================             |
     305.796     1192     439.1       45    SwPowerCap   |===================             |
     356.636     1237     516.8       47    SwPowerCap   |====================            |
     407.390     1237     516.8       47    SwPowerCap   |====================            |
     458.116     1237     593.6       49    SwPowerCap   |====================            |
     508.803     1237     593.6       49    SwPowerCap   |====================            |
     559.635     1117     665.2       49    SwPowerCap   |==================              |
     610.312     1117     665.2       49    SwPowerCap   |==================              |
     661.282     1200     738.4       49    SwPowerCap   |====================            |
     711.962     1200     738.4       49    SwPowerCap   |====================            |
     762.953     1125     812.8       50    SwPowerCap   |==================              |
     813.595     1125     812.8       50    SwPowerCap   |==================              |
     864.531     1170     883.5       50    SwPowerCap   |===================             |
     915.275     1170     883.5       50    SwPowerCap   |===================             |
     966.228     1170     956.7       50    SwPowerCap   |===================             |
    1016.939     1170     956.7       50    SwPowerCap   |===================             |
    1067.949     1162    1016.3       50    SwPowerCap   |===================             |
    1119.651     1162    1016.3       50    SwPowerCap   |===================             |
    1170.656     1170    1002.2       51    SwPowerCap   |===================             |
    1221.405     1155    1002.2       51    SwPowerCap   |===================             |
    1272.405     1155     997.8       51    SwPowerCap   |===================             |
    1323.138     1170     997.8       51    SwPowerCap   |===================             |
    1373.999     1170     994.3       51    SwPowerCap   |===================             |
    1424.876     1200     989.5       51    SwPowerCap   |====================            |
    1475.587     1200     989.5       51    SwPowerCap   |====================            |
    1526.283     1192     988.1       51    SwPowerCap   |===================             |
    1577.163     1192     988.1       51    SwPowerCap   |===================             |
    1627.901     1200     991.6       52    SwPowerCap   |====================            |
    1678.907     1200     991.6       52    SwPowerCap   |====================            |
    1729.660     1140     990.4       52    SwPowerCap   |===================             |
    1780.676     1140     990.4       52    SwPowerCap   |===================             |
    1833.407     1200     991.5       52    SwPowerCap   |====================            |
    1884.403     1200     991.5       52    SwPowerCap   |====================            |
    1935.155     1177     992.4       52    SwPowerCap   |===================             |
    1986.159     1177     992.4       52    SwPowerCap   |===================             |
    2036.908     1177     997.1       52    SwPowerCap   |===================             |
    2087.778     1177     997.1       52    SwPowerCap   |===================             |
    2138.597     1230     996.3       52    SwPowerCap   |====================            |
    2189.495     1230     996.3       52    SwPowerCap   |====================            |
    2240.351     1132     998.5       53    SwPowerCap   |==================              |
    2291.222     1132     998.5       53    SwPowerCap   |==================              |
    2342.050     1140     999.1       52    SwPowerCap   |===================             |
    2392.879     1140     999.1       52    SwPowerCap   |===================             |
    2443.755     1132     998.5       53    SwPowerCap   |==================              |
    2494.512     1132     998.5       53    SwPowerCap   |==================              |
    2545.345     1162     998.2       52    SwPowerCap   |===================             |
    2596.162     1162     998.2       52    SwPowerCap   |===================             |
    2647.014     1147     997.0       52    SwPowerCap   |===================             |
    2697.919     1147     997.0       52    SwPowerCap   |===================             |
    2748.771     1147     996.3       53    SwPowerCap   |===================             |
    2799.662     1147     996.3       53    SwPowerCap   |===================             |
    2850.544     1147     997.9       53    SwPowerCap   |===================             |
    2901.404     1147     997.9       53    SwPowerCap   |===================             |
    2952.282     1177     997.5       53    SwPowerCap   |===================             |
    3003.124     1177     997.5       53    SwPowerCap   |===================             |
    3054.019     1185     995.6       53    SwPowerCap   |===================             |
    3104.775     1185     995.6       53    SwPowerCap   |===================             |
    3155.774     1162     997.5       53    SwPowerCap   |===================             |
    3206.525     1162     997.5       53    SwPowerCap   |===================             |
    3257.531     1185     994.4       53    SwPowerCap   |===================             |
    3308.281     1185     994.4       53    SwPowerCap   |===================             |
    3359.158     1140     995.5       53    SwPowerCap   |===================             |
    3409.981     1140     995.5       53    SwPowerCap   |===================             |
    3460.731     1147     995.5       53    SwPowerCap   |===================             |
    3511.469     1147     995.5       53    SwPowerCap   |===================             |
    3562.350     1222     993.1       53    SwPowerCap   |====================            |
    3613.087     1222     993.1       53    SwPowerCap   |====================            |
    3664.126     1132     994.8       54    SwPowerCap   |==================              |
    3714.872     1132     994.8       54    SwPowerCap   |==================              |
    3765.924     1162     994.2       53    SwPowerCap   |===================             |
    3816.652     1162     994.2       53    SwPowerCap   |===================             |
    3867.704     1170     994.4       53    SwPowerCap   |===================             |
    3918.405     1170     994.4       53    SwPowerCap   |===================             |
    3969.414     1192     993.0       53    SwPowerCap   |===================             |
Average Runtime: 804.751 us
Average Throughput: 1366.28 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3914.279 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3921 J (avg 1001.7 W over window)
SM Clock: avg 1299.0 MHz sd 161.2 MHz min 1155 MHz max 1965 MHz
Power: avg 890.0 W min 254.308 W max 1004.69 W
Temp: avg 61.6 C min 45 C max 64 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.220     1965     254.3       45          none   |================================|
      52.142     1965     254.3       45          none   |================================|
     102.877     1965     333.8       56          none   |================================|
     153.882     1965     333.8       56          none   |================================|
     204.625     1207     409.3       56    SwPowerCap   |====================            |
     255.625     1207     409.3       56    SwPowerCap   |====================            |
     306.381     1305     484.5       58    SwPowerCap   |=====================           |
     357.283     1305     484.5       58    SwPowerCap   |=====================           |
     408.001     1350     562.7       59    SwPowerCap   |======================          |
     459.030     1350     562.7       59    SwPowerCap   |======================          |
     509.750     1350     625.7       60    SwPowerCap   |======================          |
     560.749     1350     625.7       60    SwPowerCap   |======================          |
     611.501     1155     709.5       60    SwPowerCap   |===================             |
     661.686     1155     709.5       60    SwPowerCap   |===================             |
     712.449     1245     782.5       60    SwPowerCap   |====================            |
     763.467     1245     782.5       60    SwPowerCap   |====================            |
     814.225     1260     856.2       61    SwPowerCap   |=====================           |
     865.240     1260     856.2       61    SwPowerCap   |=====================           |
     918.945     1237     929.0       61    SwPowerCap   |====================            |
     969.890     1237     929.0       61    SwPowerCap   |====================            |
    1020.630     1290    1004.7       62    SwPowerCap   |=====================           |
    1071.630     1290    1004.7       62    SwPowerCap   |=====================           |
    1122.401     1305    1002.1       62    SwPowerCap   |=====================           |
    1173.457     1305    1002.1       62    SwPowerCap   |=====================           |
    1238.529     1297    1000.5       62    SwPowerCap   |=====================           |
    1289.267     1237    1000.5       62    SwPowerCap   |====================            |
    1343.266     1237    1002.0       62    SwPowerCap   |====================            |
    1394.000     1237     996.2       62    SwPowerCap   |====================            |
    1454.047     1237     996.2       62    SwPowerCap   |====================            |
    1505.809     1237     989.2       62    SwPowerCap   |====================            |
    1561.789     1237     989.2       62    SwPowerCap   |====================            |
    1615.566     1305     994.0       62    SwPowerCap   |=====================           |
    1667.573     1305     994.0       62    SwPowerCap   |=====================           |
    1719.335     1282     996.4       63    SwPowerCap   |=====================           |
    1770.386     1282     996.4       63    SwPowerCap   |=====================           |
    1822.111     1260     995.1       62    SwPowerCap   |=====================           |
    1873.065     1260     995.1       62    SwPowerCap   |=====================           |
    1923.814     1282     996.1       63    SwPowerCap   |=====================           |
    1974.747     1282     996.1       63    SwPowerCap   |=====================           |
    2025.534     1237     995.7       63    SwPowerCap   |====================            |
    2076.526     1237     995.7       63    SwPowerCap   |====================            |
    2127.246     1290     993.7       63    SwPowerCap   |=====================           |
    2178.286     1290     993.7       63    SwPowerCap   |=====================           |
    2229.056     1260     994.8       63    SwPowerCap   |=====================           |
    2280.036     1260     994.8       63    SwPowerCap   |=====================           |
    2330.760     1237     993.8       63    SwPowerCap   |====================            |
    2381.691     1237     993.8       63    SwPowerCap   |====================            |
    2432.485     1237     993.8       63    SwPowerCap   |====================            |
    2483.448     1237     993.8       63    SwPowerCap   |====================            |
    2534.205     1282     995.4       63    SwPowerCap   |=====================           |
    2585.200     1282     995.4       63    SwPowerCap   |=====================           |
    2636.151     1297     993.3       63    SwPowerCap   |=====================           |
    2686.998     1297     993.3       63    SwPowerCap   |=====================           |
    2737.850     1245     993.7       63    SwPowerCap   |====================            |
    2788.748     1245     993.7       63    SwPowerCap   |====================            |
    2839.591     1237     994.8       63    SwPowerCap   |====================            |
    2890.509     1282     994.8       63    SwPowerCap   |=====================           |
    2941.282     1282     992.9       63    SwPowerCap   |=====================           |
    2992.202     1237     992.9       63    SwPowerCap   |====================            |
    3043.069     1237     992.8       63    SwPowerCap   |====================            |
    3093.970     1297     992.9       63    SwPowerCap   |=====================           |
    3144.813     1297     992.9       64    SwPowerCap   |=====================           |
    3195.725     1282     993.3       64    SwPowerCap   |=====================           |
    3246.630     1282     993.3       64    SwPowerCap   |=====================           |
    3297.450     1245     994.8       64    SwPowerCap   |====================            |
    3348.379     1245     994.8       64    SwPowerCap   |====================            |
    3399.127     1252     995.4       64    SwPowerCap   |====================            |
    3450.008     1252     995.4       64    SwPowerCap   |====================            |
    3505.849     1237     995.5       64    SwPowerCap   |====================            |
    3557.850     1237     995.5       64    SwPowerCap   |====================            |
    3608.556     1230     995.7       64    SwPowerCap   |====================            |
    3660.627     1230     995.7       64    SwPowerCap   |====================            |
    3711.263     1237     995.3       64    SwPowerCap   |====================            |
    3762.171     1237     995.3       64    SwPowerCap   |====================            |
    3812.815     1237     995.6       64    SwPowerCap   |====================            |
    3863.625     1237     995.6       64    SwPowerCap   |====================            |
Average Runtime: 780.248 us
Average Throughput: 1409.18 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3817.522 ms (73 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3786 J (avg 991.8 W over window)
SM Clock: avg 1352.5 MHz sd 127.9 MHz min 1282 MHz max 1965 MHz
Power: avg 890.5 W min 252.662 W max 1017.14 W
Temp: avg 51.7 C min 37 C max 54 C
Throttle: SwPowerCap

Trace (73 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.404     1965     252.7       37          none   |================================|
      52.619     1965     252.7       37          none   |================================|
     103.338     1965     302.6       46          none   |================================|
     154.317     1342     302.6       46          none   |======================          |
     205.184     1342     380.7       47    SwPowerCap   |======================          |
     256.372     1372     460.7       47    SwPowerCap   |======================          |
     311.162     1372     460.7       49    SwPowerCap   |======================          |
     363.562     1372     541.2       50    SwPowerCap   |======================          |
     414.692     1372     541.2       50    SwPowerCap   |======================          |
     468.095     1372     619.2       51    SwPowerCap   |======================          |
     523.271     1372     619.2       51    SwPowerCap   |======================          |
     587.267     1282     690.0       51    SwPowerCap   |=====================           |
     643.037     1282     690.0       51    SwPowerCap   |=====================           |
     705.001     1312     763.1       51    SwPowerCap   |=====================           |
     758.862     1320     835.4       51    SwPowerCap   |=====================           |
     819.710     1320     835.4       51    SwPowerCap   |=====================           |
     877.685     1335     898.0       52    SwPowerCap   |======================          |
     932.551     1335     898.0       52    SwPowerCap   |======================          |
     983.438     1327     985.5       52    SwPowerCap   |======================          |
    1035.153     1327     985.5       52    SwPowerCap   |======================          |
    1093.074     1327    1017.1       52    SwPowerCap   |======================          |
    1143.782     1327    1017.1       52    SwPowerCap   |======================          |
    1194.488     1320    1007.0       52    SwPowerCap   |=====================           |
    1245.193     1320    1007.0       52    SwPowerCap   |=====================           |
    1295.878     1312    1002.1       52    SwPowerCap   |=====================           |
    1346.575     1312    1002.1       52    SwPowerCap   |=====================           |
    1397.364     1320     996.4       52    SwPowerCap   |=====================           |
    1448.170     1320     996.4       52    SwPowerCap   |=====================           |
    1498.944     1327     991.7       53    SwPowerCap   |======================          |
    1549.765     1327     991.7       53    SwPowerCap   |======================          |
    1600.599     1320     993.7       52    SwPowerCap   |=====================           |
    1651.313     1320     993.7       52    SwPowerCap   |=====================           |
    1702.069     1312     995.1       52    SwPowerCap   |=====================           |
    1752.740     1312     995.1       52    SwPowerCap   |=====================           |
    1803.575     1320     996.1       53    SwPowerCap   |=====================           |
    1854.277     1327     996.1       53    SwPowerCap   |======================          |
    1905.042     1327     994.8       53    SwPowerCap   |======================          |
    1955.917     1312     994.8       53    SwPowerCap   |=====================           |
    2006.708     1312     994.0       53    SwPowerCap   |=====================           |
    2057.496     1327     993.7       53    SwPowerCap   |======================          |
    2108.205     1327     993.7       53    SwPowerCap   |======================          |
    2159.032     1320     993.5       53    SwPowerCap   |=====================           |
    2209.874     1320     993.5       53    SwPowerCap   |=====================           |
    2260.816     1327     993.0       53    SwPowerCap   |======================          |
    2318.598     1327     993.0       53    SwPowerCap   |======================          |
    2369.648     1320     992.6       53    SwPowerCap   |=====================           |
    2420.346     1320     992.6       53    SwPowerCap   |=====================           |
    2471.483     1320     992.2       53    SwPowerCap   |=====================           |
    2523.180     1320     992.2       53    SwPowerCap   |=====================           |
    2574.215     1320     990.8       53    SwPowerCap   |=====================           |
    2624.946     1320     990.8       53    SwPowerCap   |=====================           |
    2675.974     1335     991.0       53    SwPowerCap   |======================          |
    2735.871     1335     991.0       53    SwPowerCap   |======================          |
    2789.921     1320     991.2       53    SwPowerCap   |=====================           |
    2844.755     1320     991.2       53    SwPowerCap   |=====================           |
    2895.914     1327     990.8       53    SwPowerCap   |======================          |
    2947.699     1327     990.8       53    SwPowerCap   |======================          |
    3000.889     1320     991.0       53    SwPowerCap   |=====================           |
    3051.734     1320     991.0       53    SwPowerCap   |=====================           |
    3103.712     1320     991.1       53    SwPowerCap   |=====================           |
    3155.674     1320     991.1       53    SwPowerCap   |=====================           |
    3206.629     1320     991.0       53    SwPowerCap   |=====================           |
    3257.425     1327     991.0       53    SwPowerCap   |======================          |
    3308.278     1327     991.5       53    SwPowerCap   |======================          |
    3359.221     1320     990.7       53    SwPowerCap   |=====================           |
    3410.130     1320     990.7       53    SwPowerCap   |=====================           |
    3461.010     1327     990.5       54    SwPowerCap   |======================          |
    3511.928     1327     990.5       54    SwPowerCap   |======================          |
    3562.738     1320     990.3       53    SwPowerCap   |=====================           |
    3613.599     1320     990.3       53    SwPowerCap   |=====================           |
    3664.364     1327     990.4       54    SwPowerCap   |======================          |
    3715.285     1327     990.4       54    SwPowerCap   |======================          |
    3766.104     1335     990.7       54    SwPowerCap   |======================          |
Average Runtime: 765.742 us
Average Throughput: 1435.88 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3940.300 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3936 J (avg 998.9 W over window)
SM Clock: avg 1304.7 MHz sd 117.4 MHz min 1192 MHz max 1965 MHz
Power: avg 889.6 W min 257.231 W max 1005.43 W
Temp: avg 48.5 C min 32 C max 51 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.192     1965     257.2       32          none   |================================|
      53.162     1965     257.2       32          none   |================================|
     104.095     1522     337.4       43          none   |=========================       |
     154.971     1522     337.4       43          none   |=========================       |
     205.881     1192     411.3       43    SwPowerCap   |===================             |
     256.761     1192     411.3       43    SwPowerCap   |===================             |
     307.629     1267     484.8       45    SwPowerCap   |=====================           |
     361.392     1267     484.8       45    SwPowerCap   |=====================           |
     412.153     1327     565.5       46    SwPowerCap   |======================          |
     465.057     1327     565.5       46    SwPowerCap   |======================          |
     515.953     1327     643.0       47    SwPowerCap   |======================          |
     566.824     1327     643.0       47    SwPowerCap   |======================          |
     618.763     1200     711.4       46    SwPowerCap   |====================            |
     669.682     1200     711.4       46    SwPowerCap   |====================            |
     720.589     1282     784.4       47    SwPowerCap   |=====================           |
     771.484     1282     784.4       47    SwPowerCap   |=====================           |
     822.295     1282     858.4       48    SwPowerCap   |=====================           |
     882.482     1282     858.4       48    SwPowerCap   |=====================           |
     933.263     1282     931.6       48    SwPowerCap   |=====================           |
     984.270     1282     931.6       48    SwPowerCap   |=====================           |
    1034.980     1282    1005.4       48    SwPowerCap   |=====================           |
    1086.063     1282    1000.3       48    SwPowerCap   |=====================           |
    1136.844     1282    1000.3       48    SwPowerCap   |=====================           |
    1187.920     1290    1000.8       49    SwPowerCap   |=====================           |
    1238.726     1290    1000.8       49    SwPowerCap   |=====================           |
    1289.704     1290    1000.7       49    SwPowerCap   |=====================           |
    1399.210     1282     993.8       49    SwPowerCap   |=====================           |
    1449.959     1282     993.8       49    SwPowerCap   |=====================           |
    1500.832     1282     988.7       49    SwPowerCap   |=====================           |
    1551.485     1282     988.7       49    SwPowerCap   |=====================           |
    1602.430     1275     993.3       49    SwPowerCap   |=====================           |
    1653.113     1275     993.3       49    SwPowerCap   |=====================           |
    1704.066     1282     994.7       49    SwPowerCap   |=====================           |
    1754.712     1282     994.7       49    SwPowerCap   |=====================           |
    1805.502     1282     995.0       49    SwPowerCap   |=====================           |
    1856.172     1282     995.0       49    SwPowerCap   |=====================           |
    1907.066     1282     994.5       50    SwPowerCap   |=====================           |
    1957.785     1282     994.5       50    SwPowerCap   |=====================           |
    2008.767     1282     994.1       50    SwPowerCap   |=====================           |
    2059.395     1282     994.1       50    SwPowerCap   |=====================           |
    2110.288     1282     993.5       50    SwPowerCap   |=====================           |
    2160.958     1282     993.5       50    SwPowerCap   |=====================           |
    2211.940     1282     992.5       50    SwPowerCap   |=====================           |
    2262.603     1282     992.5       50    SwPowerCap   |=====================           |
    2313.529     1282     992.4       50    SwPowerCap   |=====================           |
    2364.194     1282     992.4       50    SwPowerCap   |=====================           |
    2414.929     1290     993.2       50    SwPowerCap   |=====================           |
    2465.785     1290     993.2       50    SwPowerCap   |=====================           |
    2516.541     1282     993.1       50    SwPowerCap   |=====================           |
    2567.304     1282     993.1       50    SwPowerCap   |=====================           |
    2618.094     1282     992.7       50    SwPowerCap   |=====================           |
    2668.841     1282     992.7       50    SwPowerCap   |=====================           |
    2719.530     1290     991.5       50    SwPowerCap   |=====================           |
    2770.330     1290     991.5       50    SwPowerCap   |=====================           |
    2820.970     1290     991.6       50    SwPowerCap   |=====================           |
    2871.765     1290     991.6       50    SwPowerCap   |=====================           |
    2922.459     1282     991.6       50    SwPowerCap   |=====================           |
    2973.209     1282     991.6       50    SwPowerCap   |=====================           |
    3023.947     1282     991.5       50    SwPowerCap   |=====================           |
    3074.721     1282     991.5       50    SwPowerCap   |=====================           |
    3125.500     1282     991.5       50    SwPowerCap   |=====================           |
    3176.227     1282     991.5       50    SwPowerCap   |=====================           |
    3226.956     1290     991.8       51    SwPowerCap   |=====================           |
    3277.681     1290     991.8       51    SwPowerCap   |=====================           |
    3328.423     1282     992.9       51    SwPowerCap   |=====================           |
    3379.072     1282     992.9       51    SwPowerCap   |=====================           |
    3430.875     1282     992.8       51    SwPowerCap   |=====================           |
    3481.693     1282     992.8       51    SwPowerCap   |=====================           |
    3532.465     1282     992.9       51    SwPowerCap   |=====================           |
    3583.246     1282     992.9       51    SwPowerCap   |=====================           |
    3634.078     1282     992.6       51    SwPowerCap   |=====================           |
    3684.961     1282     992.6       51    SwPowerCap   |=====================           |
    3736.762     1282     992.8       51    SwPowerCap   |=====================           |
    3787.676     1282     992.7       51    SwPowerCap   |=====================           |
    3838.400     1282     992.7       51    SwPowerCap   |=====================           |
    3889.318     1282     992.7       51    SwPowerCap   |=====================           |
Average Runtime: 789.583 us
Average Throughput: 1392.52 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3842.819 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3772 J (avg 981.6 W over window)
SM Clock: avg 1342.0 MHz sd 129.5 MHz min 1282 MHz max 1965 MHz
Power: avg 887.9 W min 245.351 W max 1017.03 W
Temp: avg 51.9 C min 36 C max 54 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.360     1965     245.4       36          none   |================================|
      51.508     1965     277.6       44          none   |================================|
     102.452     1965     277.6       44          none   |================================|
     153.211     1410     366.0       47    SwPowerCap   |=======================         |
     204.181     1410     366.0       47    SwPowerCap   |=======================         |
     254.975     1365     444.9       48    SwPowerCap   |======================          |
     305.735     1365     444.9       48    SwPowerCap   |======================          |
     356.533     1372     524.0       49    SwPowerCap   |======================          |
     407.452     1372     524.0       49    SwPowerCap   |======================          |
     458.211     1372     603.8       50    SwPowerCap   |======================          |
     509.105     1372     603.8       50    SwPowerCap   |======================          |
     559.934     1305     678.0       50    SwPowerCap   |=====================           |
     610.852     1305     678.0       50    SwPowerCap   |=====================           |
     661.712     1290     750.6       51    SwPowerCap   |=====================           |
     712.608     1290     750.6       51    SwPowerCap   |=====================           |
     763.483     1282     824.8       51    SwPowerCap   |=====================           |
     814.363     1282     824.8       51    SwPowerCap   |=====================           |
     865.249     1305     898.5       51    SwPowerCap   |=====================           |
     916.099     1305     898.5       51    SwPowerCap   |=====================           |
     966.973     1305     973.1       52    SwPowerCap   |=====================           |
    1017.863     1305     973.1       52    SwPowerCap   |=====================           |
    1068.740     1305    1017.0       52    SwPowerCap   |=====================           |
    1119.613     1305    1017.0       52    SwPowerCap   |=====================           |
    1170.529     1320    1005.2       52    SwPowerCap   |=====================           |
    1221.375     1320    1005.2       52    SwPowerCap   |=====================           |
    1272.255     1320    1002.4       52    SwPowerCap   |=====================           |
    1323.001     1320    1002.4       52    SwPowerCap   |=====================           |
    1373.817     1305     997.1       52    SwPowerCap   |=====================           |
    1424.740     1305     997.1       52    SwPowerCap   |=====================           |
    1475.513     1305     991.7       52    SwPowerCap   |=====================           |
    1527.340     1305     991.7       52    SwPowerCap   |=====================           |
    1584.217     1305     989.8       52    SwPowerCap   |=====================           |
    1644.094     1320     993.1       53    SwPowerCap   |=====================           |
    1694.907     1320     993.1       53    SwPowerCap   |=====================           |
    1745.729     1320     992.7       53    SwPowerCap   |=====================           |
    1799.744     1320     992.7       53    SwPowerCap   |=====================           |
    1850.554     1320     994.5       53    SwPowerCap   |=====================           |
    1901.462     1320     994.5       53    SwPowerCap   |=====================           |
    1952.390     1305     995.4       53    SwPowerCap   |=====================           |
    2003.289     1305     995.4       53    SwPowerCap   |=====================           |
    2054.132     1320     994.5       53    SwPowerCap   |=====================           |
    2105.061     1320     994.5       53    SwPowerCap   |=====================           |
    2155.821     1305     993.6       53    SwPowerCap   |=====================           |
    2206.762     1305     993.6       53    SwPowerCap   |=====================           |
    2257.506     1305     992.7       53    SwPowerCap   |=====================           |
    2308.432     1305     992.7       53    SwPowerCap   |=====================           |
    2359.200     1305     992.3       53    SwPowerCap   |=====================           |
    2409.273     1305     992.3       53    SwPowerCap   |=====================           |
    2459.976     1320     994.4       53    SwPowerCap   |=====================           |
    2510.856     1320     994.4       53    SwPowerCap   |=====================           |
    2561.555     1305     993.7       53    SwPowerCap   |=====================           |
    2612.466     1305     993.7       53    SwPowerCap   |=====================           |
    2663.160     1305     992.5       53    SwPowerCap   |=====================           |
    2714.111     1305     992.5       53    SwPowerCap   |=====================           |
    2764.791     1305     991.9       53    SwPowerCap   |=====================           |
    2815.776     1305     991.9       53    SwPowerCap   |=====================           |
    2866.477     1305     990.6       53    SwPowerCap   |=====================           |
    2917.441     1305     990.6       53    SwPowerCap   |=====================           |
    2968.122     1305     989.9       54    SwPowerCap   |=====================           |
    3019.113     1305     989.9       54    SwPowerCap   |=====================           |
    3069.813     1305     990.3       54    SwPowerCap   |=====================           |
    3120.814     1305     990.3       54    SwPowerCap   |=====================           |
    3171.516     1320     989.7       54    SwPowerCap   |=====================           |
    3222.457     1320     989.7       54    SwPowerCap   |=====================           |
    3273.173     1305     989.3       54    SwPowerCap   |=====================           |
    3323.941     1305     989.3       54    SwPowerCap   |=====================           |
    3374.648     1320     990.8       54    SwPowerCap   |=====================           |
    3425.596     1320     990.8       54    SwPowerCap   |=====================           |
    3476.361     1305     989.4       54    SwPowerCap   |=====================           |
    3528.269     1305     989.4       54    SwPowerCap   |=====================           |
    3579.241     1305     989.0       54    SwPowerCap   |=====================           |
    3632.100     1305     989.0       54    SwPowerCap   |=====================           |
    3682.979     1305     989.1       54    SwPowerCap   |=====================           |
    3735.853     1305     989.1       54    SwPowerCap   |=====================           |
    3789.734     1305     989.6       54    SwPowerCap   |=====================           |
Average Runtime: 773.948 us
Average Throughput: 1420.65 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 4032.231 ms (79 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3964 J (avg 983.3 W over window)
SM Clock: avg 1241.4 MHz sd 150.2 MHz min 1117 MHz max 1965 MHz
Power: avg 890.0 W min 260.226 W max 1008.92 W
Temp: avg 48.0 C min 32 C max 51 C
Throttle: SwPowerCap

Trace (79 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.210     1965     260.2       32          none   |================================|
      51.923     1965     260.2       37          none   |================================|
     102.651     1965     260.2       37          none   |================================|
     153.645     1222     345.5       41    SwPowerCap   |====================            |
     204.401     1222     345.5       41    SwPowerCap   |====================            |
     255.360     1125     404.5       41    SwPowerCap   |==================              |
     306.103     1305     404.5       41    SwPowerCap   |=====================           |
     357.095     1305     501.4       45    SwPowerCap   |=====================           |
     407.870     1237     501.4       45    SwPowerCap   |====================            |
     458.729     1237     574.3       46    SwPowerCap   |====================            |
     510.505     1117     646.2       46    SwPowerCap   |==================              |
     561.529     1117     646.2       46    SwPowerCap   |==================              |
     612.236     1185     719.8       46    SwPowerCap   |===================             |
     663.156     1185     719.8       46    SwPowerCap   |===================             |
     713.901     1185     791.2       47    SwPowerCap   |===================             |
     764.908     1185     791.2       47    SwPowerCap   |===================             |
     815.642     1162     863.9       47    SwPowerCap   |===================             |
     866.596     1162     863.9       47    SwPowerCap   |===================             |
     917.357     1230     937.0       48    SwPowerCap   |====================            |
     968.175     1230     937.0       48    SwPowerCap   |====================            |
    1019.025     1162    1008.9       48    SwPowerCap   |===================             |
    1069.818     1162    1008.9       48    SwPowerCap   |===================             |
    1120.710     1230     997.8       48    SwPowerCap   |====================            |
    1171.522     1230     997.8       48    SwPowerCap   |====================            |
    1222.346     1260     999.0       48    SwPowerCap   |=====================           |
    1273.225     1260     999.0       48    SwPowerCap   |=====================           |
    1323.950     1252     992.7       49    SwPowerCap   |====================            |
    1374.992     1252     992.7       49    SwPowerCap   |====================            |
    1425.828     1207     988.5       48    SwPowerCap   |====================            |
    1476.749     1207     988.5       48    SwPowerCap   |====================            |
    1527.643     1252     987.5       49    SwPowerCap   |====================            |
    1578.553     1252     987.5       49    SwPowerCap   |====================            |
    1629.464     1237     985.8       49    SwPowerCap   |====================            |
    1680.405     1237     985.8       49    SwPowerCap   |====================            |
    1731.282     1170     990.2       49    SwPowerCap   |===================             |
    1782.171     1170     990.2       49    SwPowerCap   |===================             |
    1833.055     1215     991.1       49    SwPowerCap   |====================            |
    1883.952     1215     991.1       49    SwPowerCap   |====================            |
    1934.858     1162     991.9       49    SwPowerCap   |===================             |
    1985.656     1162     991.9       49    SwPowerCap   |===================             |
    2036.539     1200     990.9       49    SwPowerCap   |====================            |
    2087.301     1200     990.9       49    SwPowerCap   |====================            |
    2138.121     1267     989.9       50    SwPowerCap   |=====================           |
    2188.942     1267     989.9       50    SwPowerCap   |=====================           |
    2239.799     1162     990.3       49    SwPowerCap   |===================             |
    2290.659     1162     990.3       49    SwPowerCap   |===================             |
    2341.449     1192     990.8       49    SwPowerCap   |===================             |
    2391.610     1192     990.8       49    SwPowerCap   |===================             |
    2442.494     1237     989.4       50    SwPowerCap   |====================            |
    2494.378     1237     989.4       50    SwPowerCap   |====================            |
    2545.297     1290     993.6       50    SwPowerCap   |=====================           |
    2597.181     1290     993.6       50    SwPowerCap   |=====================           |
    2648.100     1185     995.3       50    SwPowerCap   |===================             |
    2698.861     1185     995.3       50    SwPowerCap   |===================             |
    2749.952     1275     992.1       50    SwPowerCap   |=====================           |
    2800.716     1275     992.1       50    SwPowerCap   |=====================           |
    2851.783     1200     991.0       50    SwPowerCap   |====================            |
    2902.566     1200     991.0       50    SwPowerCap   |====================            |
    2953.527     1275     989.5       50    SwPowerCap   |=====================           |
    3004.286     1275     989.5       50    SwPowerCap   |=====================           |
    3055.161     1200     992.0       50    SwPowerCap   |====================            |
    3105.912     1200     992.0       50    SwPowerCap   |====================            |
    3156.933     1230     992.8       50    SwPowerCap   |====================            |
    3207.754     1162     992.8       50    SwPowerCap   |===================             |
    3261.811     1162     993.2       50    SwPowerCap   |===================             |
    3316.671     1267     991.6       50    SwPowerCap   |=====================           |
    3367.627     1267     991.6       50    SwPowerCap   |=====================           |
    3419.368     1170     992.2       50    SwPowerCap   |===================             |
    3470.378     1170     992.2       50    SwPowerCap   |===================             |
    3521.130     1170     991.0       50    SwPowerCap   |===================             |
    3572.095     1170     991.0       50    SwPowerCap   |===================             |
    3622.820     1267     989.2       51    SwPowerCap   |=====================           |
    3673.872     1267     989.2       51    SwPowerCap   |=====================           |
    3726.642     1200     990.5       50    SwPowerCap   |====================            |
    3777.679     1200     990.5       50    SwPowerCap   |====================            |
    3828.402     1200     992.3       50    SwPowerCap   |====================            |
    3879.402     1200     992.3       50    SwPowerCap   |====================            |
    3930.214     1200     993.3       51    SwPowerCap   |====================            |
    3981.270     1200     993.3       51    SwPowerCap   |====================            |
Average Runtime: 805.324 us
Average Throughput: 1365.3 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3841.994 ms (72 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3823 J (avg 995.1 W over window)
SM Clock: avg 1337.9 MHz sd 110.1 MHz min 1245 MHz max 1965 MHz
Power: avg 881.2 W min 244.863 W max 1004.45 W
Temp: avg 51.7 C min 36 C max 54 C
Throttle: SwPowerCap

Trace (72 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.434     1965     244.9       36          none   |================================|
      51.778     1965     244.9       36          none   |================================|
     102.699     1432     328.4       46          none   |=======================         |
     152.757     1432     328.4       46          none   |=======================         |
     203.536     1327     390.8       47    SwPowerCap   |======================          |
     254.472     1327     390.8       47    SwPowerCap   |======================          |
     305.310     1387     472.3       49    SwPowerCap   |=======================         |
     356.287     1387     472.3       49    SwPowerCap   |=======================         |
     406.963     1372     553.2       50    SwPowerCap   |======================          |
     457.983     1372     553.2       50    SwPowerCap   |======================          |
     513.743     1245     640.9       50    SwPowerCap   |====================            |
     569.744     1245     640.9       50    SwPowerCap   |====================            |
     620.625     1267     712.6       50    SwPowerCap   |=====================           |
     671.429     1267     712.6       50    SwPowerCap   |=====================           |
     728.317     1305     786.1       50    SwPowerCap   |=====================           |
     779.067     1305     786.1       50    SwPowerCap   |=====================           |
     829.869     1320     861.7       51    SwPowerCap   |=====================           |
     880.743     1320     861.7       51    SwPowerCap   |=====================           |
     931.548     1327     937.4       52    SwPowerCap   |======================          |
     983.365     1327     937.4       52    SwPowerCap   |======================          |
    1100.215     1320    1004.5       52    SwPowerCap   |=====================           |
    1151.212     1320    1004.5       52    SwPowerCap   |=====================           |
    1201.949     1305     999.7       52    SwPowerCap   |=====================           |
    1252.948     1305     999.7       52    SwPowerCap   |=====================           |
    1303.684     1327     997.8       52    SwPowerCap   |======================          |
    1354.629     1327     997.8       52    SwPowerCap   |======================          |
    1405.359     1327     992.0       52    SwPowerCap   |======================          |
    1456.326     1327     992.0       52    SwPowerCap   |======================          |
    1507.091     1327     988.7       52    SwPowerCap   |======================          |
    1558.049     1327     988.7       52    SwPowerCap   |======================          |
    1608.801     1335     992.2       53    SwPowerCap   |======================          |
    1659.702     1335     992.2       53    SwPowerCap   |======================          |
    1710.461     1305     993.2       52    SwPowerCap   |=====================           |
    1761.465     1305     993.2       52    SwPowerCap   |=====================           |
    1812.203     1305     992.8       53    SwPowerCap   |=====================           |
    1863.230     1305     992.8       53    SwPowerCap   |=====================           |
    1913.968     1305     992.3       53    SwPowerCap   |=====================           |
    1964.991     1305     992.3       53    SwPowerCap   |=====================           |
    2015.723     1305     992.6       53    SwPowerCap   |=====================           |
    2066.742     1305     992.6       53    SwPowerCap   |=====================           |
    2117.622     1327     992.7       53    SwPowerCap   |======================          |
    2168.622     1327     992.7       53    SwPowerCap   |======================          |
    2219.402     1305     992.5       53    SwPowerCap   |=====================           |
    2270.331     1305     992.5       53    SwPowerCap   |=====================           |
    2321.061     1320     991.7       53    SwPowerCap   |=====================           |
    2371.938     1320     991.7       53    SwPowerCap   |=====================           |
    2422.706     1320     990.9       53    SwPowerCap   |=====================           |
    2474.622     1320     990.9       53    SwPowerCap   |=====================           |
    2526.358     1320     990.7       53    SwPowerCap   |=====================           |
    2578.269     1320     990.7       53    SwPowerCap   |=====================           |
    2631.119     1305     990.7       53    SwPowerCap   |=====================           |
    2682.814     1305     990.7       53    SwPowerCap   |=====================           |
    2733.625     1305     990.4       53    SwPowerCap   |=====================           |
    2791.447     1305     990.4       53    SwPowerCap   |=====================           |
    2842.330     1305     988.4       53    SwPowerCap   |=====================           |
    2893.318     1305     988.5       53    SwPowerCap   |=====================           |
    2945.150     1305     988.5       53    SwPowerCap   |=====================           |
    2997.022     1320     989.2       54    SwPowerCap   |=====================           |
    3116.053     1305     987.8       53    SwPowerCap   |=====================           |
    3167.109     1305     987.8       53    SwPowerCap   |=====================           |
    3232.095     1305     988.8       54    SwPowerCap   |=====================           |
    3282.960     1305     988.8       54    SwPowerCap   |=====================           |
    3333.708     1320     989.0       54    SwPowerCap   |=====================           |
    3384.640     1320     989.0       54    SwPowerCap   |=====================           |
    3435.448     1335     990.6       54    SwPowerCap   |======================          |
    3486.292     1335     990.6       54    SwPowerCap   |======================          |
    3537.160     1327     991.6       54    SwPowerCap   |======================          |
    3587.973     1327     991.6       54    SwPowerCap   |======================          |
    3638.825     1327     990.6       54    SwPowerCap   |======================          |
    3689.600     1327     990.6       54    SwPowerCap   |======================          |
    3740.440     1327     992.1       54    SwPowerCap   |======================          |
    3791.204     1312     992.1       54    SwPowerCap   |=====================           |
Average Runtime: 765.231 us
Average Throughput: 1436.84 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3802.334 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3787 J (avg 996.0 W over window)
SM Clock: avg 1345.8 MHz sd 109.4 MHz min 1230 MHz max 1965 MHz
Power: avg 886.0 W min 248.503 W max 1010.68 W
Temp: avg 55.6 C min 39 C max 58 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.439     1965     248.5       39          none   |================================|
      51.869     1965     248.5       39          none   |================================|
     102.941     1492     315.4       49          none   |========================        |
     153.889     1492     315.4       49          none   |========================        |
     204.660     1350     392.8       50    SwPowerCap   |======================          |
     255.098     1350     392.8       50    SwPowerCap   |======================          |
     305.525     1365     470.7       51    SwPowerCap   |======================          |
     355.648     1365     470.7       51    SwPowerCap   |======================          |
     407.430     1350     550.5       53    SwPowerCap   |======================          |
     457.954     1350     550.5       53    SwPowerCap   |======================          |
     508.424     1350     629.7       54    SwPowerCap   |======================          |
     559.117     1350     629.7       54    SwPowerCap   |======================          |
     609.889     1230     705.9       54    SwPowerCap   |====================            |
     660.325     1230     705.9       54    SwPowerCap   |====================            |
     711.424     1275     777.3       54    SwPowerCap   |=====================           |
     762.234     1275     777.3       54    SwPowerCap   |=====================           |
     813.045     1282     850.3       55    SwPowerCap   |=====================           |
     863.430     1282     850.3       55    SwPowerCap   |=====================           |
     913.678     1312     923.9       55    SwPowerCap   |=====================           |
     964.410     1312     923.9       55    SwPowerCap   |=====================           |
    1015.276     1350     998.2       55    SwPowerCap   |======================          |
    1065.698     1350     998.2       55    SwPowerCap   |======================          |
    1116.806     1357    1010.7       56    SwPowerCap   |======================          |
    1167.248     1357    1010.7       56    SwPowerCap   |======================          |
    1217.314     1335    1008.1       56    SwPowerCap   |======================          |
    1268.410     1335    1008.1       56    SwPowerCap   |======================          |
    1319.280     1312    1003.4       56    SwPowerCap   |=====================           |
    1369.624     1312    1003.4       56    SwPowerCap   |=====================           |
    1420.733     1335     998.1       56    SwPowerCap   |======================          |
    1471.991     1335     998.1       56    SwPowerCap   |======================          |
    1522.102     1327     994.9       56    SwPowerCap   |======================          |
    1573.237     1327     994.9       56    SwPowerCap   |======================          |
    1623.961     1335     992.2       56    SwPowerCap   |======================          |
    1674.254     1335     992.2       56    SwPowerCap   |======================          |
    1724.890     1342     995.2       57    SwPowerCap   |======================          |
    1775.829     1342     995.2       57    SwPowerCap   |======================          |
    1826.542     1327     996.1       57    SwPowerCap   |======================          |
    1876.759     1327     996.1       57    SwPowerCap   |======================          |
    1927.253     1327     997.1       57    SwPowerCap   |======================          |
    1977.338     1327     997.1       57    SwPowerCap   |======================          |
    2027.966     1312     997.6       57    SwPowerCap   |=====================           |
    2079.029     1312     997.6       57    SwPowerCap   |=====================           |
    2129.720     1327     995.2       57    SwPowerCap   |======================          |
    2181.108     1327     995.2       57    SwPowerCap   |======================          |
    2231.781     1335     994.8       57    SwPowerCap   |======================          |
    2282.217     1335     994.8       57    SwPowerCap   |======================          |
    2333.093     1335     995.9       57    SwPowerCap   |======================          |
    2383.835     1335     995.9       57    SwPowerCap   |======================          |
    2435.937     1335     996.7       57    SwPowerCap   |======================          |
    2487.291     1312     996.7       57    SwPowerCap   |=====================           |
    2540.010     1312     996.7       58    SwPowerCap   |=====================           |
    2596.781     1305     996.5       58    SwPowerCap   |=====================           |
    2648.405     1305     996.5       58    SwPowerCap   |=====================           |
    2698.801     1312     996.1       58    SwPowerCap   |=====================           |
    2754.531     1312     996.1       58    SwPowerCap   |=====================           |
    2805.299     1327     996.3       58    SwPowerCap   |======================          |
    2856.144     1327     996.3       58    SwPowerCap   |======================          |
    2918.583     1312     995.6       58    SwPowerCap   |=====================           |
    2969.124     1312     995.6       58    SwPowerCap   |=====================           |
    3019.981     1327     995.6       58    SwPowerCap   |======================          |
    3070.476     1327     995.6       58    SwPowerCap   |======================          |
    3144.131     1312     995.7       58    SwPowerCap   |=====================           |
    3194.685     1312     995.7       58    SwPowerCap   |=====================           |
    3245.716     1312     994.6       58    SwPowerCap   |=====================           |
    3296.219     1327     994.6       58    SwPowerCap   |======================          |
    3346.603     1327     994.2       58    SwPowerCap   |======================          |
    3397.543     1312     993.8       58    SwPowerCap   |=====================           |
    3447.828     1312     993.8       58    SwPowerCap   |=====================           |
    3498.443     1327     994.0       58    SwPowerCap   |======================          |
    3548.909     1327     994.0       58    SwPowerCap   |======================          |
    3599.277     1335     995.1       58    SwPowerCap   |======================          |
    3650.353     1335     995.1       58    SwPowerCap   |======================          |
    3700.656     1335     995.2       58    SwPowerCap   |======================          |
    3751.099     1335     995.2       58    SwPowerCap   |======================          |
Average Runtime: 757.869 us
Average Throughput: 1450.79 TFLOP/s
```

```
Shape: 8192 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3965.488 ms (78 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3924 J (avg 989.6 W over window)
SM Clock: avg 1227.9 MHz sd 99.5 MHz min 1110 MHz max 1965 MHz
Power: avg 894.1 W min 253.704 W max 1011.73 W
Temp: avg 44.4 C min 28 C max 47 C
Throttle: SwPowerCap

Trace (78 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.143     1965     253.7       28          none   |================================|
      51.865     1477     293.5       37          none   |========================        |
     102.706     1477     293.5       37          none   |========================        |
     153.674     1230     373.8       38    SwPowerCap   |====================            |
     204.469     1230     373.8       38    SwPowerCap   |====================            |
     255.387     1282     455.7       40    SwPowerCap   |=====================           |
     306.266     1282     455.7       40    SwPowerCap   |=====================           |
     357.200     1297     530.7       41    SwPowerCap   |=====================           |
     408.128     1297     530.7       41    SwPowerCap   |=====================           |
     458.924     1297     609.8       42    SwPowerCap   |=====================           |
     509.886     1297     609.8       42    SwPowerCap   |=====================           |
     560.942     1110     677.4       42    SwPowerCap   |==================              |
     612.875     1110     677.4       42    SwPowerCap   |==================              |
     663.668     1192     749.0       43    SwPowerCap   |===================             |
     714.563     1192     749.0       43    SwPowerCap   |===================             |
     765.414     1162     822.4       43    SwPowerCap   |===================             |
     816.270     1162     822.4       43    SwPowerCap   |===================             |
     867.142     1215     895.8       44    SwPowerCap   |====================            |
     917.966     1215     895.8       44    SwPowerCap   |====================            |
     968.716     1230     970.8       44    SwPowerCap   |====================            |
    1019.483     1230     970.8       44    SwPowerCap   |====================            |
    1070.332     1207    1011.7       44    SwPowerCap   |====================            |
    1121.123     1207    1011.7       44    SwPowerCap   |====================            |
    1171.973     1222    1001.6       44    SwPowerCap   |====================            |
    1222.581     1222    1001.6       44    SwPowerCap   |====================            |
    1273.380     1170     996.9       44    SwPowerCap   |===================             |
    1324.121     1170     996.9       44    SwPowerCap   |===================             |
    1374.862     1222     992.6       45    SwPowerCap   |====================            |
    1425.691     1222     992.6       45    SwPowerCap   |====================            |
    1476.373     1207     988.6       45    SwPowerCap   |====================            |
    1527.161     1207     988.6       45    SwPowerCap   |====================            |
    1578.003     1200     991.7       45    SwPowerCap   |====================            |
    1628.827     1200     991.7       45    SwPowerCap   |====================            |
    1679.641     1170     995.5       45    SwPowerCap   |===================             |
    1730.463     1170     995.5       45    SwPowerCap   |===================             |
    1781.230     1222     995.8       45    SwPowerCap   |====================            |
    1832.002     1222     995.8       45    SwPowerCap   |====================            |
    1883.840     1192     995.8       45    SwPowerCap   |===================             |
    1934.638     1192     995.8       45    SwPowerCap   |===================             |
    1985.368     1200     994.6       45    SwPowerCap   |====================            |
    2036.125     1200     994.6       45    SwPowerCap   |====================            |
    2086.828     1215     994.0       46    SwPowerCap   |====================            |
    2137.505     1215     994.0       46    SwPowerCap   |====================            |
    2188.218     1200     993.8       46    SwPowerCap   |====================            |
    2238.851     1200     993.8       46    SwPowerCap   |====================            |
    2289.528     1192     993.2       46    SwPowerCap   |===================             |
    2340.168     1192     993.2       46    SwPowerCap   |===================             |
    2390.851     1222     993.8       46    SwPowerCap   |====================            |
    2441.626     1222     993.8       46    SwPowerCap   |====================            |
    2492.232     1185     994.1       46    SwPowerCap   |===================             |
    2543.046     1185     994.1       46    SwPowerCap   |===================             |
    2593.763     1207     993.7       46    SwPowerCap   |====================            |
    2644.560     1207     993.7       46    SwPowerCap   |====================            |
    2695.238     1207     993.4       46    SwPowerCap   |====================            |
    2746.006     1207     993.4       46    SwPowerCap   |====================            |
    2796.781     1170     994.1       46    SwPowerCap   |===================             |
    2847.583     1170     994.1       46    SwPowerCap   |===================             |
    2898.365     1222     994.2       46    SwPowerCap   |====================            |
    2949.143     1222     994.2       46    SwPowerCap   |====================            |
    2999.929     1222     993.8       46    SwPowerCap   |====================            |
    3050.703     1207     993.8       46    SwPowerCap   |====================            |
    3101.515     1207     994.4       46    SwPowerCap   |====================            |
    3152.245     1215     994.4       46    SwPowerCap   |====================            |
    3203.044     1215     994.2       46    SwPowerCap   |====================            |
    3253.682     1222     994.6       46    SwPowerCap   |====================            |
    3304.449     1222     994.6       46    SwPowerCap   |====================            |
    3355.138     1222     995.3       46    SwPowerCap   |====================            |
    3405.859     1222     995.3       46    SwPowerCap   |====================            |
    3456.614     1237     995.5       47    SwPowerCap   |====================            |
    3507.252     1237     995.5       47    SwPowerCap   |====================            |
    3558.129     1200     996.1       47    SwPowerCap   |====================            |
    3608.811     1200     996.1       47    SwPowerCap   |====================            |
    3659.588     1222     996.0       47    SwPowerCap   |====================            |
    3710.298     1222     996.0       47    SwPowerCap   |====================            |
    3760.992     1222     996.6       47    SwPowerCap   |====================            |
    3812.837     1222     996.6       47    SwPowerCap   |====================            |
    3863.721     1222     997.2       47    SwPowerCap   |====================            |
    3914.565     1222     997.2       47    SwPowerCap   |====================            |
Average Runtime: 789.282 us
Average Throughput: 1393.05 TFLOP/s
```

</details>

### 16384x16384x4096

<details>
<summary>10 runs</summary>

```
Shape: 16384 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3862.698 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3866 J (avg 1000.9 W over window)
SM Clock: avg 1232.9 MHz sd 173.5 MHz min 1155 MHz max 1965 MHz
Power: avg 884.9 W min 240.004 W max 1008.69 W
Temp: avg 45.6 C min 29 C max 48 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.326     1965     240.0       29          none   |================================|
      57.016     1965     240.0       29          none   |================================|
     107.412     1965     292.1       36          none   |================================|
     158.510     1965     292.1       36          none   |================================|
     208.739     1192     389.2       40    SwPowerCap   |===================             |
     259.705     1192     389.2       40    SwPowerCap   |===================             |
     310.947     1260     455.5       41    SwPowerCap   |=====================           |
     361.798     1260     455.5       41    SwPowerCap   |=====================           |
     412.227     1237     531.2       43    SwPowerCap   |====================            |
     463.156     1237     531.2       43    SwPowerCap   |====================            |
     513.668     1237     609.8       44    SwPowerCap   |====================            |
     564.508     1237     609.8       44    SwPowerCap   |====================            |
     614.916     1155     684.4       44    SwPowerCap   |===================             |
     665.710     1155     684.4       44    SwPowerCap   |===================             |
     715.822     1170     770.2       44    SwPowerCap   |===================             |
     766.579     1170     770.2       44    SwPowerCap   |===================             |
     817.709     1177     844.8       45    SwPowerCap   |===================             |
     868.488     1177     844.8       45    SwPowerCap   |===================             |
     919.581     1192     906.0       45    SwPowerCap   |===================             |
     970.376     1192     906.0       45    SwPowerCap   |===================             |
    1021.177     1200     982.7       46    SwPowerCap   |====================            |
    1071.975     1200     982.7       46    SwPowerCap   |====================            |
    1122.288     1215    1008.7       46    SwPowerCap   |====================            |
    1173.199     1215    1008.7       46    SwPowerCap   |====================            |
    1223.501     1185    1003.4       46    SwPowerCap   |===================             |
    1274.336     1192    1003.4       46    SwPowerCap   |===================             |
    1324.712     1192    1000.2       46    SwPowerCap   |===================             |
    1375.575     1185     995.7       46    SwPowerCap   |===================             |
    1425.875     1185     995.7       46    SwPowerCap   |===================             |
    1476.761     1177     993.2       46    SwPowerCap   |===================             |
    1527.071     1177     993.2       46    SwPowerCap   |===================             |
    1577.899     1192     994.1       47    SwPowerCap   |===================             |
    1628.245     1192     994.1       47    SwPowerCap   |===================             |
    1679.111     1185     997.7       47    SwPowerCap   |===================             |
    1729.619     1185     997.7       47    SwPowerCap   |===================             |
    1780.482     1192     999.0       47    SwPowerCap   |===================             |
    1830.849     1192     999.0       47    SwPowerCap   |===================             |
    1881.713     1192     998.6       47    SwPowerCap   |===================             |
    1931.935     1192     998.6       47    SwPowerCap   |===================             |
    1982.690     1192     997.3       47    SwPowerCap   |===================             |
    2033.019     1192     997.3       47    SwPowerCap   |===================             |
    2083.756     1200     996.4       47    SwPowerCap   |====================            |
    2134.920     1200     996.4       47    SwPowerCap   |====================            |
    2185.709     1185     996.2       47    SwPowerCap   |===================             |
    2235.848     1185     996.2       47    SwPowerCap   |===================             |
    2286.681     1192     996.3       47    SwPowerCap   |===================             |
    2337.012     1192     996.3       47    SwPowerCap   |===================             |
    2387.800     1192     996.6       47    SwPowerCap   |===================             |
    2438.118     1192     996.6       47    SwPowerCap   |===================             |
    2489.038     1185     996.2       47    SwPowerCap   |===================             |
    2539.481     1185     996.2       47    SwPowerCap   |===================             |
    2590.365     1192     996.1       47    SwPowerCap   |===================             |
    2640.624     1192     996.1       47    SwPowerCap   |===================             |
    2691.495     1200     996.0       48    SwPowerCap   |====================            |
    2742.633     1200     996.0       48    SwPowerCap   |====================            |
    2793.564     1185     996.1       48    SwPowerCap   |===================             |
    2844.704     1185     996.1       48    SwPowerCap   |===================             |
    2895.556     1185     995.8       48    SwPowerCap   |===================             |
    2945.815     1185     995.8       48    SwPowerCap   |===================             |
    2996.674     1185     995.7       48    SwPowerCap   |===================             |
    3046.828     1185     995.7       48    SwPowerCap   |===================             |
    3097.692     1185     995.7       48    SwPowerCap   |===================             |
    3147.904     1185     995.7       48    SwPowerCap   |===================             |
    3198.782     1185     995.7       48    SwPowerCap   |===================             |
    3249.898     1185     995.7       48    SwPowerCap   |===================             |
    3300.726     1185     996.0       48    SwPowerCap   |===================             |
    3351.779     1185     996.0       48    SwPowerCap   |===================             |
    3402.781     1185     995.9       48    SwPowerCap   |===================             |
    3453.894     1185     995.9       48    SwPowerCap   |===================             |
    3504.864     1185     996.0       48    SwPowerCap   |===================             |
    3555.823     1185     996.0       48    SwPowerCap   |===================             |
    3606.891     1177     996.1       48    SwPowerCap   |===================             |
    3657.876     1177     996.1       48    SwPowerCap   |===================             |
    3708.967     1185     996.2       48    SwPowerCap   |===================             |
    3760.023     1185     996.2       48    SwPowerCap   |===================             |
    3811.164     1192     996.2       48    SwPowerCap   |===================             |
Average Runtime: 1554.25 us
Average Throughput: 1414.85 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3812.886 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3755 J (avg 985.1 W over window)
SM Clock: avg 1343.0 MHz sd 133.7 MHz min 1222 MHz max 1965 MHz
Power: avg 888.9 W min 245.633 W max 1036.23 W
Temp: avg 54.5 C min 40 C max 56 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.635     1965     245.6       40          none   |================================|
      56.325     1965     264.4       40          none   |================================|
     107.293     1965     264.4       40          none   |================================|
     158.216     1545     374.5       51          none   |=========================       |
     209.224     1545     374.5       51          none   |=========================       |
     260.087     1335     451.9       52    SwPowerCap   |======================          |
     311.076     1335     451.9       52    SwPowerCap   |======================          |
     361.847     1335     514.1       53    SwPowerCap   |======================          |
     412.987     1335     514.1       53    SwPowerCap   |======================          |
     463.689     1357     592.7       54    SwPowerCap   |======================          |
     513.849     1357     592.7       54    SwPowerCap   |======================          |
     564.622     1222     684.1       55    SwPowerCap   |====================            |
     614.860     1222     684.1       55    SwPowerCap   |====================            |
     665.755     1275     754.1       54    SwPowerCap   |=====================           |
     715.867     1275     754.1       54    SwPowerCap   |=====================           |
     766.727     1297     813.4       54    SwPowerCap   |=====================           |
     816.937     1297     813.4       54    SwPowerCap   |=====================           |
     867.867     1312     890.7       55    SwPowerCap   |=====================           |
     918.085     1312     890.7       55    SwPowerCap   |=====================           |
     969.000     1312     978.6       55    SwPowerCap   |=====================           |
    1019.681     1312     978.6       55    SwPowerCap   |=====================           |
    1070.615     1312    1036.2       55    SwPowerCap   |=====================           |
    1120.966     1312    1036.2       55    SwPowerCap   |=====================           |
    1171.846     1312    1010.3       55    SwPowerCap   |=====================           |
    1222.239     1312    1010.3       55    SwPowerCap   |=====================           |
    1273.153     1312     998.4       55    SwPowerCap   |=====================           |
    1323.598     1312     998.4       55    SwPowerCap   |=====================           |
    1374.455     1312     995.1       55    SwPowerCap   |=====================           |
    1424.792     1312     995.1       55    SwPowerCap   |=====================           |
    1475.605     1312     991.3       55    SwPowerCap   |=====================           |
    1526.794     1312     988.6       55    SwPowerCap   |=====================           |
    1577.591     1312     988.6       55    SwPowerCap   |=====================           |
    1628.770     1312     993.7       55    SwPowerCap   |=====================           |
    1679.656     1312     993.7       55    SwPowerCap   |=====================           |
    1729.805     1312     994.8       55    SwPowerCap   |=====================           |
    1780.626     1312     994.8       55    SwPowerCap   |=====================           |
    1830.897     1312     994.2       55    SwPowerCap   |=====================           |
    1881.647     1312     994.2       55    SwPowerCap   |=====================           |
    1931.914     1312     993.7       55    SwPowerCap   |=====================           |
    1982.797     1312     993.7       55    SwPowerCap   |=====================           |
    2033.518     1312     993.6       56    SwPowerCap   |=====================           |
    2084.395     1312     993.6       56    SwPowerCap   |=====================           |
    2134.854     1312     993.5       56    SwPowerCap   |=====================           |
    2185.842     1312     993.5       56    SwPowerCap   |=====================           |
    2236.263     1312     993.7       56    SwPowerCap   |=====================           |
    2287.267     1312     993.7       56    SwPowerCap   |=====================           |
    2337.498     1312     993.7       56    SwPowerCap   |=====================           |
    2388.484     1312     993.7       56    SwPowerCap   |=====================           |
    2438.593     1312     993.6       56    SwPowerCap   |=====================           |
    2489.434     1312     993.6       56    SwPowerCap   |=====================           |
    2539.637     1312     993.7       56    SwPowerCap   |=====================           |
    2590.492     1312     993.7       56    SwPowerCap   |=====================           |
    2640.788     1312     993.6       56    SwPowerCap   |=====================           |
    2691.580     1312     993.6       56    SwPowerCap   |=====================           |
    2741.685     1312     993.5       56    SwPowerCap   |=====================           |
    2792.427     1312     993.5       56    SwPowerCap   |=====================           |
    2843.549     1312     993.6       56    SwPowerCap   |=====================           |
    2894.353     1312     993.6       56    SwPowerCap   |=====================           |
    2945.438     1312     993.5       56    SwPowerCap   |=====================           |
    2996.280     1312     993.5       56    SwPowerCap   |=====================           |
    3047.152     1312     993.7       56    SwPowerCap   |=====================           |
    3098.095     1312     993.7       56    SwPowerCap   |=====================           |
    3149.139     1312     993.7       56    SwPowerCap   |=====================           |
    3200.161     1312     993.7       56    SwPowerCap   |=====================           |
    3251.121     1312     993.9       56    SwPowerCap   |=====================           |
    3302.204     1312     993.9       56    SwPowerCap   |=====================           |
    3353.226     1312     994.0       56    SwPowerCap   |=====================           |
    3404.261     1312     994.0       56    SwPowerCap   |=====================           |
    3455.204     1312     994.1       56    SwPowerCap   |=====================           |
    3506.281     1312     994.1       56    SwPowerCap   |=====================           |
    3557.276     1312     994.2       56    SwPowerCap   |=====================           |
    3608.310     1312     994.2       56    SwPowerCap   |=====================           |
    3659.484     1312     994.2       56    SwPowerCap   |=====================           |
    3710.413     1312     994.2       56    SwPowerCap   |=====================           |
    3761.470     1312     994.3       56    SwPowerCap   |=====================           |
Average Runtime: 1529.16 us
Average Throughput: 1438.06 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3862.995 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3832 J (avg 992.1 W over window)
SM Clock: avg 1339.9 MHz sd 133.3 MHz min 1185 MHz max 1965 MHz
Power: avg 882.5 W min 216.387 W max 1008.82 W
Temp: avg 48.8 C min 32 C max 52 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.625     1965     216.4       32          none   |================================|
      62.590     1965     216.4       32          none   |================================|
     113.047     1822     298.3       42          none   |==============================  |
     163.965     1822     298.3       42          none   |==============================  |
     214.457     1290     386.9       43    SwPowerCap   |=====================           |
     265.392     1290     386.9       43    SwPowerCap   |=====================           |
     315.867     1350     470.8       45    SwPowerCap   |======================          |
     366.803     1350     470.8       45    SwPowerCap   |======================          |
     416.979     1335     557.4       46    SwPowerCap   |======================          |
     467.751     1335     557.4       46    SwPowerCap   |======================          |
     518.882     1312     634.9       46    SwPowerCap   |=====================           |
     569.670     1312     634.9       46    SwPowerCap   |=====================           |
     619.821     1185     706.2       47    SwPowerCap   |===================             |
     670.752     1185     706.2       47    SwPowerCap   |===================             |
     721.037     1305     777.0       47    SwPowerCap   |=====================           |
     771.832     1305     777.0       47    SwPowerCap   |=====================           |
     822.130     1312     851.9       48    SwPowerCap   |=====================           |
     872.998     1312     851.9       48    SwPowerCap   |=====================           |
     923.402     1312     926.1       48    SwPowerCap   |=====================           |
     974.317     1312     926.1       48    SwPowerCap   |=====================           |
    1024.794     1312    1001.3       48    SwPowerCap   |=====================           |
    1075.694     1312    1001.3       48    SwPowerCap   |=====================           |
    1125.963     1312    1008.8       49    SwPowerCap   |=====================           |
    1176.876     1312    1008.8       49    SwPowerCap   |=====================           |
    1227.234     1312     993.6       49    SwPowerCap   |=====================           |
    1278.153     1312     993.6       49    SwPowerCap   |=====================           |
    1328.543     1312     990.5       49    SwPowerCap   |=====================           |
    1379.511     1312     990.5       49    SwPowerCap   |=====================           |
    1430.654     1312     983.6       49    SwPowerCap   |=====================           |
    1481.535     1312     983.6       49    SwPowerCap   |=====================           |
    1532.628     1312     980.7       49    SwPowerCap   |=====================           |
    1583.584     1312     980.7       49    SwPowerCap   |=====================           |
    1634.635     1312     983.5       49    SwPowerCap   |=====================           |
    1685.722     1312     988.3       49    SwPowerCap   |=====================           |
    1736.831     1312     988.3       49    SwPowerCap   |=====================           |
    1787.853     1312     988.4       49    SwPowerCap   |=====================           |
    1838.939     1312     988.4       49    SwPowerCap   |=====================           |
    1890.001     1312     988.5       50    SwPowerCap   |=====================           |
    1940.964     1312     988.5       50    SwPowerCap   |=====================           |
    1991.129     1312     988.5       50    SwPowerCap   |=====================           |
    2041.571     1312     988.5       50    SwPowerCap   |=====================           |
    2091.727     1312     988.1       50    SwPowerCap   |=====================           |
    2142.512     1312     988.1       50    SwPowerCap   |=====================           |
    2192.643     1312     988.2       50    SwPowerCap   |=====================           |
    2243.439     1312     988.2       50    SwPowerCap   |=====================           |
    2293.591     1312     988.2       50    SwPowerCap   |=====================           |
    2344.456     1312     988.2       50    SwPowerCap   |=====================           |
    2394.721     1312     988.3       50    SwPowerCap   |=====================           |
    2445.631     1312     988.3       50    SwPowerCap   |=====================           |
    2495.778     1312     988.1       50    SwPowerCap   |=====================           |
    2546.671     1312     988.1       50    SwPowerCap   |=====================           |
    2596.858     1312     988.6       51    SwPowerCap   |=====================           |
    2647.789     1312     988.6       51    SwPowerCap   |=====================           |
    2698.136     1312     989.4       51    SwPowerCap   |=====================           |
    2749.045     1312     989.4       51    SwPowerCap   |=====================           |
    2799.268     1312     989.6       51    SwPowerCap   |=====================           |
    2850.223     1312     989.6       51    SwPowerCap   |=====================           |
    2900.577     1312     989.8       51    SwPowerCap   |=====================           |
    2951.445     1312     989.8       51    SwPowerCap   |=====================           |
    3001.808     1312     989.7       51    SwPowerCap   |=====================           |
    3052.561     1312     989.7       51    SwPowerCap   |=====================           |
    3102.856     1312     988.8       52    SwPowerCap   |=====================           |
    3153.654     1312     988.8       52    SwPowerCap   |=====================           |
    3203.838     1312     987.9       52    SwPowerCap   |=====================           |
    3254.745     1312     987.9       52    SwPowerCap   |=====================           |
    3304.996     1305     988.5       52    SwPowerCap   |=====================           |
    3355.870     1305     988.5       52    SwPowerCap   |=====================           |
    3406.124     1312     989.1       52    SwPowerCap   |=====================           |
    3457.025     1312     989.1       52    SwPowerCap   |=====================           |
    3507.342     1312     989.5       52    SwPowerCap   |=====================           |
    3558.385     1312     989.5       52    SwPowerCap   |=====================           |
    3608.896     1312     989.1       52    SwPowerCap   |=====================           |
    3659.837     1312     989.1       52    SwPowerCap   |=====================           |
    3710.366     1312     988.7       52    SwPowerCap   |=====================           |
    3761.305     1312     988.7       52    SwPowerCap   |=====================           |
    3811.717     1312     988.5       52    SwPowerCap   |=====================           |
Average Runtime: 1546.46 us
Average Throughput: 1421.97 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3789.087 ms (74 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3689 J (avg 973.6 W over window)
SM Clock: avg 1350.9 MHz sd 127.5 MHz min 1290 MHz max 1965 MHz
Power: avg 882.3 W min 208.596 W max 1006.84 W
Temp: avg 49.3 C min 33 C max 53 C
Throttle: SwPowerCap

Trace (74 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.278     1965     208.6       33          none   |================================|
      81.247     1965     250.8       33          none   |================================|
     132.039     1965     250.8       33          none   |================================|
     182.320     1380     341.8       42    SwPowerCap   |======================          |
     233.196     1380     341.8       42    SwPowerCap   |======================          |
     283.280     1372     424.0       44    SwPowerCap   |======================          |
     334.097     1372     424.0       44    SwPowerCap   |======================          |
     385.171     1365     508.3       46    SwPowerCap   |======================          |
     435.985     1365     508.3       46    SwPowerCap   |======================          |
     486.994     1335     593.1       47    SwPowerCap   |======================          |
     537.833     1335     593.1       47    SwPowerCap   |======================          |
     587.902     1290     667.7       47    SwPowerCap   |=====================           |
     638.735     1290     667.7       47    SwPowerCap   |=====================           |
     688.922     1312     742.9       48    SwPowerCap   |=====================           |
     739.775     1312     742.9       48    SwPowerCap   |=====================           |
     789.938     1327     817.8       48    SwPowerCap   |======================          |
     840.686     1327     817.8       48    SwPowerCap   |======================          |
     890.823     1335     893.7       49    SwPowerCap   |======================          |
     941.536     1335     893.7       49    SwPowerCap   |======================          |
     991.592     1320     967.1       49    SwPowerCap   |=====================           |
    1042.389     1320     967.1       49    SwPowerCap   |=====================           |
    1092.498     1335    1006.8       49    SwPowerCap   |======================          |
    1143.250     1335    1006.8       49    SwPowerCap   |======================          |
    1193.334     1320     999.5       49    SwPowerCap   |=====================           |
    1244.135     1320     999.5       49    SwPowerCap   |=====================           |
    1295.134     1320     995.0       50    SwPowerCap   |=====================           |
    1345.934     1320     995.0       50    SwPowerCap   |=====================           |
    1396.910     1327     990.2       50    SwPowerCap   |======================          |
    1447.690     1327     990.2       50    SwPowerCap   |======================          |
    1498.603     1305     988.9       50    SwPowerCap   |=====================           |
    1549.444     1305     988.9       50    SwPowerCap   |=====================           |
    1600.433     1335     991.6       50    SwPowerCap   |======================          |
    1651.343     1327     991.6       50    SwPowerCap   |======================          |
    1702.291     1327     991.6       50    SwPowerCap   |======================          |
    1753.260     1305     993.4       50    SwPowerCap   |=====================           |
    1804.294     1305     993.4       50    SwPowerCap   |=====================           |
    1855.319     1305     991.4       50    SwPowerCap   |=====================           |
    1906.298     1305     991.4       50    SwPowerCap   |=====================           |
    1957.378     1335     992.8       50    SwPowerCap   |======================          |
    2007.654     1335     992.8       50    SwPowerCap   |======================          |
    2058.674     1335     992.9       51    SwPowerCap   |======================          |
    2109.629     1335     992.9       51    SwPowerCap   |======================          |
    2160.611     1327     992.9       51    SwPowerCap   |======================          |
    2210.653     1327     992.9       51    SwPowerCap   |======================          |
    2261.625     1320     993.6       51    SwPowerCap   |=====================           |
    2311.661     1320     993.6       51    SwPowerCap   |=====================           |
    2362.610     1320     994.4       51    SwPowerCap   |=====================           |
    2413.644     1320     994.4       51    SwPowerCap   |=====================           |
    2464.668     1327     992.8       51    SwPowerCap   |======================          |
    2515.733     1327     992.8       51    SwPowerCap   |======================          |
    2566.763     1327     993.2       52    SwPowerCap   |======================          |
    2617.774     1327     993.2       52    SwPowerCap   |======================          |
    2668.823     1335     994.5       52    SwPowerCap   |======================          |
    2719.876     1335     994.5       52    SwPowerCap   |======================          |
    2770.877     1320     992.8       52    SwPowerCap   |=====================           |
    2821.832     1320     992.8       52    SwPowerCap   |=====================           |
    2872.794     1305     993.1       52    SwPowerCap   |=====================           |
    2923.755     1305     993.1       52    SwPowerCap   |=====================           |
    2974.677     1305     993.7       52    SwPowerCap   |=====================           |
    3025.418     1305     993.7       52    SwPowerCap   |=====================           |
    3076.467     1335     993.6       52    SwPowerCap   |======================          |
    3127.591     1335     993.6       52    SwPowerCap   |======================          |
    3177.672     1327     994.1       52    SwPowerCap   |======================          |
    3228.764     1327     994.1       52    SwPowerCap   |======================          |
    3278.848     1320     994.7       52    SwPowerCap   |=====================           |
    3329.874     1320     994.7       52    SwPowerCap   |=====================           |
    3380.888     1320     993.0       52    SwPowerCap   |=====================           |
    3431.860     1320     993.0       52    SwPowerCap   |=====================           |
    3482.902     1305     993.6       53    SwPowerCap   |=====================           |
    3533.849     1305     993.6       53    SwPowerCap   |=====================           |
    3584.772     1305     992.3       53    SwPowerCap   |=====================           |
    3635.754     1305     992.3       53    SwPowerCap   |=====================           |
    3686.769     1320     991.7       53    SwPowerCap   |=====================           |
    3737.746     1320     991.7       53    SwPowerCap   |=====================           |
Average Runtime: 1521.89 us
Average Throughput: 1444.93 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3909.096 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3872 J (avg 990.5 W over window)
SM Clock: avg 1213.5 MHz sd 127.1 MHz min 1117 MHz max 1965 MHz
Power: avg 894.9 W min 246.472 W max 1015.83 W
Temp: avg 53.0 C min 37 C max 55 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.621     1965     246.5       37          none   |================================|
      59.901     1965     246.5       37          none   |================================|
     110.997     1365     332.1       47    SwPowerCap   |======================          |
     161.927     1365     332.1       47    SwPowerCap   |======================          |
     212.947     1200     409.5       47    SwPowerCap   |====================            |
     263.897     1200     409.5       47    SwPowerCap   |====================            |
     314.931     1237     488.0       50    SwPowerCap   |====================            |
     365.879     1237     488.0       50    SwPowerCap   |====================            |
     416.847     1237     569.5       51    SwPowerCap   |====================            |
     467.741     1237     569.5       51    SwPowerCap   |====================            |
     518.692     1185     647.4       51    SwPowerCap   |===================             |
     569.418     1185     647.4       51    SwPowerCap   |===================             |
     620.328     1117     716.5       52    SwPowerCap   |==================              |
     671.132     1117     716.5       52    SwPowerCap   |==================              |
     722.245     1177     790.6       52    SwPowerCap   |===================             |
     773.003     1177     790.6       52    SwPowerCap   |===================             |
     823.213     1185     864.5       52    SwPowerCap   |===================             |
     873.942     1185     864.5       52    SwPowerCap   |===================             |
     924.054     1185     939.8       53    SwPowerCap   |===================             |
     974.834     1185     939.8       53    SwPowerCap   |===================             |
    1025.205     1200    1015.8       53    SwPowerCap   |====================            |
    1076.053     1200    1015.8       53    SwPowerCap   |====================            |
    1126.324     1192    1006.6       53    SwPowerCap   |===================             |
    1177.192     1192    1006.6       53    SwPowerCap   |===================             |
    1227.416     1177    1003.9       53    SwPowerCap   |===================             |
    1278.238     1177    1003.9       53    SwPowerCap   |===================             |
    1329.370     1177    1000.6       53    SwPowerCap   |===================             |
    1380.212     1177    1000.6       53    SwPowerCap   |===================             |
    1430.342     1177     996.6       53    SwPowerCap   |===================             |
    1481.244     1177     996.6       53    SwPowerCap   |===================             |
    1531.530     1192     992.2       54    SwPowerCap   |===================             |
    1582.400     1192     992.2       54    SwPowerCap   |===================             |
    1632.669     1177     995.5       54    SwPowerCap   |===================             |
    1683.523     1177     995.5       54    SwPowerCap   |===================             |
    1733.848     1185     997.0       54    SwPowerCap   |===================             |
    1784.634     1185     997.0       54    SwPowerCap   |===================             |
    1834.763     1177     997.6       54    SwPowerCap   |===================             |
    1885.489     1177     997.6       54    SwPowerCap   |===================             |
    1936.638     1185     997.0       54    SwPowerCap   |===================             |
    1987.362     1185     997.0       54    SwPowerCap   |===================             |
    2038.068     1192     996.6       54    SwPowerCap   |===================             |
    2088.801     1192     996.6       54    SwPowerCap   |===================             |
    2139.899     1170     995.9       54    SwPowerCap   |===================             |
    2190.611     1170     995.9       54    SwPowerCap   |===================             |
    2240.835     1185     996.8       54    SwPowerCap   |===================             |
    2291.694     1185     996.8       54    SwPowerCap   |===================             |
    2342.032     1200     996.5       54    SwPowerCap   |====================            |
    2392.850     1200     996.5       54    SwPowerCap   |====================            |
    2443.303     1185     996.5       54    SwPowerCap   |===================             |
    2494.240     1185     996.5       54    SwPowerCap   |===================             |
    2544.560     1192     996.9       55    SwPowerCap   |===================             |
    2595.406     1192     996.9       55    SwPowerCap   |===================             |
    2645.500     1200     996.9       55    SwPowerCap   |====================            |
    2696.377     1200     996.9       55    SwPowerCap   |====================            |
    2746.487     1185     997.4       55    SwPowerCap   |===================             |
    2797.359     1185     997.4       55    SwPowerCap   |===================             |
    2847.493     1192     997.8       55    SwPowerCap   |===================             |
    2898.335     1192     997.8       55    SwPowerCap   |===================             |
    2948.526     1192     997.8       55    SwPowerCap   |===================             |
    2999.304     1192     997.8       55    SwPowerCap   |===================             |
    3049.445     1200     997.5       55    SwPowerCap   |====================            |
    3100.191     1200     997.5       55    SwPowerCap   |====================            |
    3150.579     1185     997.6       55    SwPowerCap   |===================             |
    3201.322     1185     997.6       55    SwPowerCap   |===================             |
    3251.562     1200     997.2       55    SwPowerCap   |====================            |
    3302.360     1200     997.2       55    SwPowerCap   |====================            |
    3352.694     1192     997.4       55    SwPowerCap   |===================             |
    3403.619     1185     997.4       55    SwPowerCap   |===================             |
    3453.857     1185     997.5       55    SwPowerCap   |===================             |
    3504.672     1192     997.5       55    SwPowerCap   |===================             |
    3554.805     1192     997.7       55    SwPowerCap   |===================             |
    3605.721     1200     997.7       55    SwPowerCap   |====================            |
    3655.936     1200     997.7       55    SwPowerCap   |====================            |
    3706.729     1177     997.7       55    SwPowerCap   |===================             |
    3757.062     1177     997.7       55    SwPowerCap   |===================             |
    3807.983     1200     997.3       55    SwPowerCap   |====================            |
    3858.412     1200     997.3       55    SwPowerCap   |====================            |
Average Runtime: 1548.81 us
Average Throughput: 1419.81 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3857.879 ms (76 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3848 J (avg 997.6 W over window)
SM Clock: avg 1279.7 MHz sd 173.5 MHz min 1140 MHz max 1965 MHz
Power: avg 891.2 W min 249.119 W max 1009 W
Temp: avg 53.7 C min 37 C max 56 C
Throttle: SwPowerCap

Trace (76 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.639     1965     249.1       37          none   |================================|
      55.293     1965     249.1       37          none   |================================|
     106.077     1965     329.7       47          none   |================================|
     157.040     1965     329.7       47          none   |================================|
     207.925     1177     403.2       48    SwPowerCap   |===================             |
     258.837     1177     403.2       48    SwPowerCap   |===================             |
     309.890     1230     482.9       50    SwPowerCap   |====================            |
     360.853     1230     482.9       50    SwPowerCap   |====================            |
     411.906     1207     565.1       51    SwPowerCap   |====================            |
     462.847     1207     565.1       51    SwPowerCap   |====================            |
     513.915     1177     640.3       52    SwPowerCap   |===================             |
     564.839     1177     640.3       52    SwPowerCap   |===================             |
     615.909     1170     715.0       53    SwPowerCap   |===================             |
     666.956     1170     715.0       53    SwPowerCap   |===================             |
     717.967     1140     785.1       53    SwPowerCap   |===================             |
     768.996     1140     785.1       53    SwPowerCap   |===================             |
     819.995     1162     859.0       53    SwPowerCap   |===================             |
     871.072     1162     859.0       53    SwPowerCap   |===================             |
     921.947     1155     933.6       53    SwPowerCap   |===================             |
     972.885     1155     933.6       53    SwPowerCap   |===================             |
    1023.679     1177    1008.1       54    SwPowerCap   |===================             |
    1074.494     1177    1008.1       54    SwPowerCap   |===================             |
    1125.421     1162    1009.0       54    SwPowerCap   |===================             |
    1176.202     1162    1009.0       54    SwPowerCap   |===================             |
    1227.225     1155    1005.4       54    SwPowerCap   |===================             |
    1277.985     1155    1005.4       54    SwPowerCap   |===================             |
    1328.122     1162    1000.8       54    SwPowerCap   |===================             |
    1378.899     1162    1000.8       54    SwPowerCap   |===================             |
    1428.994     1155     996.7       54    SwPowerCap   |===================             |
    1479.785     1155     996.7       54    SwPowerCap   |===================             |
    1530.909     1162     990.8       54    SwPowerCap   |===================             |
    1581.671     1162     990.8       54    SwPowerCap   |===================             |
    1631.849     1200     991.6       55    SwPowerCap   |====================            |
    1682.649     1200     991.6       55    SwPowerCap   |====================            |
    1732.859     1192     995.5       55    SwPowerCap   |===================             |
    1783.762     1192     995.5       55    SwPowerCap   |===================             |
    1833.949     1207     995.9       55    SwPowerCap   |====================            |
    1885.013     1207     995.9       55    SwPowerCap   |====================            |
    1935.197     1252     996.4       55    SwPowerCap   |====================            |
    1986.072     1252     996.4       55    SwPowerCap   |====================            |
    2036.795     1305     995.3       55    SwPowerCap   |=====================           |
    2087.716     1305     995.3       55    SwPowerCap   |=====================           |
    2138.077     1305     994.5       55    SwPowerCap   |=====================           |
    2188.944     1305     994.5       55    SwPowerCap   |=====================           |
    2239.336     1305     994.2       55    SwPowerCap   |=====================           |
    2290.227     1305     994.2       55    SwPowerCap   |=====================           |
    2340.335     1305     994.7       55    SwPowerCap   |=====================           |
    2391.088     1305     994.7       55    SwPowerCap   |=====================           |
    2441.446     1305     994.9       55    SwPowerCap   |=====================           |
    2492.241     1305     994.9       55    SwPowerCap   |=====================           |
    2542.472     1305     994.5       55    SwPowerCap   |=====================           |
    2593.260     1305     994.5       55    SwPowerCap   |=====================           |
    2643.366     1305     994.5       55    SwPowerCap   |=====================           |
    2694.223     1305     994.5       55    SwPowerCap   |=====================           |
    2744.525     1305     994.1       55    SwPowerCap   |=====================           |
    2795.495     1305     994.1       55    SwPowerCap   |=====================           |
    2845.882     1305     994.8       55    SwPowerCap   |=====================           |
    2896.823     1305     994.8       56    SwPowerCap   |=====================           |
    2947.185     1305     994.8       56    SwPowerCap   |=====================           |
    2998.045     1305     995.4       56    SwPowerCap   |=====================           |
    3048.629     1305     995.4       56    SwPowerCap   |=====================           |
    3099.553     1305     995.6       56    SwPowerCap   |=====================           |
    3149.897     1305     995.6       56    SwPowerCap   |=====================           |
    3200.778     1305     995.6       56    SwPowerCap   |=====================           |
    3251.135     1305     995.6       56    SwPowerCap   |=====================           |
    3301.985     1305     995.0       56    SwPowerCap   |=====================           |
    3352.219     1305     995.0       56    SwPowerCap   |=====================           |
    3403.008     1305     995.1       56    SwPowerCap   |=====================           |
    3453.349     1305     995.1       56    SwPowerCap   |=====================           |
    3504.090     1305     995.7       56    SwPowerCap   |=====================           |
    3554.354     1305     995.7       56    SwPowerCap   |=====================           |
    3605.095     1305     995.7       56    SwPowerCap   |=====================           |
    3655.278     1305     995.7       56    SwPowerCap   |=====================           |
    3706.085     1305     995.9       56    SwPowerCap   |=====================           |
    3756.344     1305     995.9       56    SwPowerCap   |=====================           |
    3807.286     1237     995.6       56    SwPowerCap   |====================            |
Average Runtime: 1504.01 us
Average Throughput: 1462.11 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3847.345 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3754 J (avg 975.9 W over window)
SM Clock: avg 1336.7 MHz sd 105.2 MHz min 1305 MHz max 1965 MHz
Power: avg 886.6 W min 238.29 W max 1015.83 W
Temp: avg 47.8 C min 33 C max 49 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.613     1965     238.3       33          none   |================================|
      86.864     1965     238.3       33          none   |================================|
     137.043     1350     326.6       40    SwPowerCap   |======================          |
     187.829     1350     326.6       40    SwPowerCap   |======================          |
     238.083     1312     388.5       42    SwPowerCap   |=====================           |
     288.846     1312     388.5       42    SwPowerCap   |=====================           |
     338.981     1357     485.1       45    SwPowerCap   |======================          |
     389.760     1357     485.1       45    SwPowerCap   |======================          |
     440.155     1357     567.5       46    SwPowerCap   |======================          |
     491.010     1357     567.5       46    SwPowerCap   |======================          |
     541.260     1372     643.2       47    SwPowerCap   |======================          |
     592.161     1372     643.2       47    SwPowerCap   |======================          |
     643.277     1305     714.6       47    SwPowerCap   |=====================           |
     694.163     1305     714.6       47    SwPowerCap   |=====================           |
     744.291     1305     788.7       48    SwPowerCap   |=====================           |
     795.217     1305     788.7       48    SwPowerCap   |=====================           |
     845.363     1320     864.2       48    SwPowerCap   |=====================           |
     896.314     1320     864.2       48    SwPowerCap   |=====================           |
     947.430     1305     939.5       49    SwPowerCap   |=====================           |
     998.484     1305     939.5       49    SwPowerCap   |=====================           |
    1049.507     1327    1015.8       49    SwPowerCap   |======================          |
    1100.572     1327    1015.8       49    SwPowerCap   |======================          |
    1151.648     1305    1003.9       49    SwPowerCap   |=====================           |
    1202.249     1305    1003.9       49    SwPowerCap   |=====================           |
    1252.490     1320    1002.0       49    SwPowerCap   |=====================           |
    1303.513     1320    1002.0       49    SwPowerCap   |=====================           |
    1353.646     1320     997.2       49    SwPowerCap   |=====================           |
    1404.778     1320     997.2       49    SwPowerCap   |=====================           |
    1454.899     1320     991.8       49    SwPowerCap   |=====================           |
    1505.985     1305     988.5       49    SwPowerCap   |=====================           |
    1556.921     1305     988.5       49    SwPowerCap   |=====================           |
    1607.981     1327     990.5       49    SwPowerCap   |======================          |
    1658.926     1327     990.5       49    SwPowerCap   |======================          |
    1709.981     1335     992.1       49    SwPowerCap   |======================          |
    1760.886     1335     992.1       49    SwPowerCap   |======================          |
    1812.008     1305     992.1       49    SwPowerCap   |=====================           |
    1863.029     1305     992.1       49    SwPowerCap   |=====================           |
    1914.000     1320     991.7       49    SwPowerCap   |=====================           |
    1964.111     1320     991.7       49    SwPowerCap   |=====================           |
    2015.040     1305     990.7       49    SwPowerCap   |=====================           |
    2066.120     1305     990.7       49    SwPowerCap   |=====================           |
    2117.164     1305     989.9       49    SwPowerCap   |=====================           |
    2168.176     1305     989.9       49    SwPowerCap   |=====================           |
    2219.263     1305     989.6       49    SwPowerCap   |=====================           |
    2270.241     1305     989.6       49    SwPowerCap   |=====================           |
    2321.332     1320     989.9       49    SwPowerCap   |=====================           |
    2372.306     1320     989.9       49    SwPowerCap   |=====================           |
    2422.485     1320     990.2       49    SwPowerCap   |=====================           |
    2473.412     1320     990.2       49    SwPowerCap   |=====================           |
    2524.536     1320     990.2       49    SwPowerCap   |=====================           |
    2575.517     1320     990.2       49    SwPowerCap   |=====================           |
    2626.602     1320     989.9       49    SwPowerCap   |=====================           |
    2677.614     1320     989.9       49    SwPowerCap   |=====================           |
    2728.593     1320     989.6       49    SwPowerCap   |=====================           |
    2779.667     1320     989.6       49    SwPowerCap   |=====================           |
    2830.607     1320     989.3       49    SwPowerCap   |=====================           |
    2881.677     1320     989.3       49    SwPowerCap   |=====================           |
    2932.646     1320     989.2       49    SwPowerCap   |=====================           |
    2983.714     1320     989.2       49    SwPowerCap   |=====================           |
    3034.620     1305     989.4       49    SwPowerCap   |=====================           |
    3085.678     1305     989.4       49    SwPowerCap   |=====================           |
    3136.718     1320     989.7       49    SwPowerCap   |=====================           |
    3186.980     1320     989.7       49    SwPowerCap   |=====================           |
    3238.067     1320     990.0       49    SwPowerCap   |=====================           |
    3288.892     1320     990.0       49    SwPowerCap   |=====================           |
    3339.973     1305     990.6       49    SwPowerCap   |=====================           |
    3390.823     1305     990.6       49    SwPowerCap   |=====================           |
    3441.975     1305     990.2       49    SwPowerCap   |=====================           |
    3492.835     1305     990.2       49    SwPowerCap   |=====================           |
    3542.976     1320     990.7       49    SwPowerCap   |=====================           |
    3593.849     1320     990.7       49    SwPowerCap   |=====================           |
    3644.064     1320     991.5       49    SwPowerCap   |=====================           |
    3694.960     1320     991.5       49    SwPowerCap   |=====================           |
    3745.115     1305     991.6       49    SwPowerCap   |=====================           |
    3796.005     1305     991.6       49    SwPowerCap   |=====================           |
Average Runtime: 1531.31 us
Average Throughput: 1436.04 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3913.021 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3894 J (avg 995.3 W over window)
SM Clock: avg 1264.9 MHz sd 147.6 MHz min 1155 MHz max 1965 MHz
Power: avg 891.8 W min 230.727 W max 1012.72 W
Temp: avg 54.3 C min 38 C max 57 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.313     1965     230.7       38          none   |================================|
      56.675     1965     272.6       47          none   |================================|
     107.821     1965     272.6       47          none   |================================|
     158.774     1297     363.2       48    SwPowerCap   |=====================           |
     208.923     1297     363.2       48    SwPowerCap   |=====================           |
     260.067     1305     449.7       50    SwPowerCap   |=====================           |
     311.165     1305     449.7       50    SwPowerCap   |=====================           |
     361.332     1267     531.6       51    SwPowerCap   |=====================           |
     411.808     1267     531.6       51    SwPowerCap   |=====================           |
     461.953     1297     609.9       52    SwPowerCap   |=====================           |
     512.241     1297     609.9       52    SwPowerCap   |=====================           |
     562.482     1155     682.1       52    SwPowerCap   |===================             |
     612.643     1155     682.1       52    SwPowerCap   |===================             |
     663.769     1170     753.6       53    SwPowerCap   |===================             |
     714.215     1170     753.6       53    SwPowerCap   |===================             |
     765.352     1170     826.4       53    SwPowerCap   |===================             |
     815.526     1170     826.4       53    SwPowerCap   |===================             |
     865.683     1215     899.0       54    SwPowerCap   |====================            |
     916.741     1215     899.0       54    SwPowerCap   |====================            |
     967.761     1230     973.2       54    SwPowerCap   |====================            |
    1018.270     1230     973.2       54    SwPowerCap   |====================            |
    1069.444     1185    1012.7       54    SwPowerCap   |===================             |
    1120.611     1185    1012.7       54    SwPowerCap   |===================             |
    1171.710     1215    1005.9       54    SwPowerCap   |====================            |
    1222.886     1215    1005.9       54    SwPowerCap   |====================            |
    1273.931     1170    1000.3       54    SwPowerCap   |===================             |
    1325.055     1170    1000.3       54    SwPowerCap   |===================             |
    1376.219     1192     994.9       55    SwPowerCap   |===================             |
    1427.290     1192     994.9       55    SwPowerCap   |===================             |
    1477.403     1170     990.4       55    SwPowerCap   |===================             |
    1528.379     1170     990.4       55    SwPowerCap   |===================             |
    1579.448     1170     990.4       55    SwPowerCap   |===================             |
    1630.455     1170     990.4       55    SwPowerCap   |===================             |
    1681.568     1170     993.0       55    SwPowerCap   |===================             |
    1732.584     1170     993.0       55    SwPowerCap   |===================             |
    1783.608     1177     994.3       55    SwPowerCap   |===================             |
    1834.711     1177     994.3       55    SwPowerCap   |===================             |
    1885.691     1230     994.2       55    SwPowerCap   |====================            |
    1936.803     1230     994.2       55    SwPowerCap   |====================            |
    1987.774     1267     993.8       55    SwPowerCap   |=====================           |
    2038.150     1267     993.8       55    SwPowerCap   |=====================           |
    2089.348     1275     992.7       55    SwPowerCap   |=====================           |
    2140.485     1275     992.7       55    SwPowerCap   |=====================           |
    2190.638     1260     992.8       56    SwPowerCap   |=====================           |
    2241.634     1260     992.8       56    SwPowerCap   |=====================           |
    2292.745     1275     992.7       56    SwPowerCap   |=====================           |
    2343.651     1275     992.7       56    SwPowerCap   |=====================           |
    2393.786     1275     993.8       56    SwPowerCap   |=====================           |
    2445.700     1275     993.8       56    SwPowerCap   |=====================           |
    2496.074     1275     993.6       56    SwPowerCap   |=====================           |
    2546.939     1275     993.6       56    SwPowerCap   |=====================           |
    2597.128     1275     993.7       56    SwPowerCap   |=====================           |
    2648.064     1260     993.7       56    SwPowerCap   |=====================           |
    2698.224     1260     993.7       56    SwPowerCap   |=====================           |
    2749.155     1237     993.6       56    SwPowerCap   |====================            |
    2799.439     1237     993.6       56    SwPowerCap   |====================            |
    2850.356     1282     994.6       56    SwPowerCap   |=====================           |
    2900.578     1282     994.6       56    SwPowerCap   |=====================           |
    2951.519     1237     994.5       56    SwPowerCap   |====================            |
    3001.848     1237     994.5       56    SwPowerCap   |====================            |
    3052.625     1237     994.4       56    SwPowerCap   |====================            |
    3102.852     1237     994.4       56    SwPowerCap   |====================            |
    3153.675     1237     993.9       56    SwPowerCap   |====================            |
    3203.926     1237     993.9       56    SwPowerCap   |====================            |
    3254.738     1267     993.2       56    SwPowerCap   |=====================           |
    3304.901     1267     993.2       56    SwPowerCap   |=====================           |
    3355.691     1237     993.3       56    SwPowerCap   |====================            |
    3405.997     1237     993.3       56    SwPowerCap   |====================            |
    3457.037     1237     993.5       56    SwPowerCap   |====================            |
    3507.488     1237     993.5       56    SwPowerCap   |====================            |
    3558.370     1260     993.2       56    SwPowerCap   |=====================           |
    3608.698     1260     993.2       56    SwPowerCap   |=====================           |
    3659.621     1290     993.9       57    SwPowerCap   |=====================           |
    3710.115     1290     993.9       57    SwPowerCap   |=====================           |
    3761.005     1282     994.6       57    SwPowerCap   |=====================           |
    3811.292     1282     994.6       57    SwPowerCap   |=====================           |
    3862.196     1275     994.6       57    SwPowerCap   |=====================           |
Average Runtime: 1563.36 us
Average Throughput: 1406.6 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3844.160 ms (75 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3859 J (avg 1003.9 W over window)
SM Clock: avg 1314.9 MHz sd 110.5 MHz min 1170 MHz max 1965 MHz
Power: avg 891.2 W min 219.573 W max 1009.66 W
Temp: avg 42.7 C min 26 C max 45 C
Throttle: SwPowerCap

Trace (75 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.308     1965     219.6       26          none   |================================|
      98.185     1965     219.6       26          none   |================================|
     148.884     1312     316.1       35          none   |=====================           |
     199.081     1312     316.1       35          none   |=====================           |
     249.869     1327     382.7       37    SwPowerCap   |======================          |
     299.971     1327     382.7       37    SwPowerCap   |======================          |
     350.830     1327     467.5       39    SwPowerCap   |======================          |
     400.947     1327     467.5       39    SwPowerCap   |======================          |
     451.884     1357     552.6       40    SwPowerCap   |======================          |
     502.135     1357     552.6       40    SwPowerCap   |======================          |
     553.048     1170     649.7       41    SwPowerCap   |===================             |
     603.129     1170     649.7       41    SwPowerCap   |===================             |
     654.004     1282     723.6       40    SwPowerCap   |=====================           |
     704.080     1297     723.6       40    SwPowerCap   |=====================           |
     754.982     1297     798.3       41    SwPowerCap   |=====================           |
     806.056     1297     874.0       42    SwPowerCap   |=====================           |
     856.972     1297     874.0       42    SwPowerCap   |=====================           |
     908.013     1305     933.4       42    SwPowerCap   |=====================           |
     958.990     1305     933.4       42    SwPowerCap   |=====================           |
    1009.817     1305    1009.7       43    SwPowerCap   |=====================           |
    1060.733     1305    1009.7       43    SwPowerCap   |=====================           |
    1110.791     1305    1006.1       43    SwPowerCap   |=====================           |
    1161.712     1305    1006.1       43    SwPowerCap   |=====================           |
    1211.807     1290    1003.0       43    SwPowerCap   |=====================           |
    1262.639     1290    1003.0       43    SwPowerCap   |=====================           |
    1313.574     1297     998.3       43    SwPowerCap   |=====================           |
    1364.470     1297     998.3       43    SwPowerCap   |=====================           |
    1415.328     1305     993.5       43    SwPowerCap   |=====================           |
    1466.263     1305     993.5       43    SwPowerCap   |=====================           |
    1517.086     1297     992.0       43    SwPowerCap   |=====================           |
    1567.989     1297     992.0       43    SwPowerCap   |=====================           |
    1618.697     1290     995.9       43    SwPowerCap   |=====================           |
    1669.691     1290     995.9       43    SwPowerCap   |=====================           |
    1720.403     1305     997.3       44    SwPowerCap   |=====================           |
    1771.421     1305     997.3       44    SwPowerCap   |=====================           |
    1822.122     1290     996.8       44    SwPowerCap   |=====================           |
    1872.193     1290     996.8       44    SwPowerCap   |=====================           |
    1922.858     1290     997.7       44    SwPowerCap   |=====================           |
    1973.885     1290     997.7       44    SwPowerCap   |=====================           |
    2024.232     1290     996.4       44    SwPowerCap   |=====================           |
    2075.310     1290     996.4       44    SwPowerCap   |=====================           |
    2126.056     1297     996.2       44    SwPowerCap   |=====================           |
    2177.190     1297     996.2       44    SwPowerCap   |=====================           |
    2227.856     1297     995.9       44    SwPowerCap   |=====================           |
    2278.956     1297     995.9       44    SwPowerCap   |=====================           |
    2329.696     1290     996.5       44    SwPowerCap   |=====================           |
    2379.912     1290     996.5       44    SwPowerCap   |=====================           |
    2430.636     1305     996.1       44    SwPowerCap   |=====================           |
    2480.830     1305     996.1       44    SwPowerCap   |=====================           |
    2531.655     1290     995.3       44    SwPowerCap   |=====================           |
    2581.840     1290     995.3       44    SwPowerCap   |=====================           |
    2632.640     1297     995.6       45    SwPowerCap   |=====================           |
    2682.813     1297     995.6       45    SwPowerCap   |=====================           |
    2733.693     1297     995.4       45    SwPowerCap   |=====================           |
    2783.857     1297     995.4       45    SwPowerCap   |=====================           |
    2834.683     1305     995.6       45    SwPowerCap   |=====================           |
    2884.756     1305     995.6       45    SwPowerCap   |=====================           |
    2935.568     1290     994.0       45    SwPowerCap   |=====================           |
    2985.690     1290     994.0       45    SwPowerCap   |=====================           |
    3035.855     1290     994.2       45    SwPowerCap   |=====================           |
    3085.946     1290     994.2       45    SwPowerCap   |=====================           |
    3136.644     1305     994.5       45    SwPowerCap   |=====================           |
    3186.872     1305     994.5       45    SwPowerCap   |=====================           |
    3237.583     1290     993.9       45    SwPowerCap   |=====================           |
    3287.812     1290     993.9       45    SwPowerCap   |=====================           |
    3338.582     1320     993.4       45    SwPowerCap   |=====================           |
    3388.753     1320     993.4       45    SwPowerCap   |=====================           |
    3439.574     1290     994.6       45    SwPowerCap   |=====================           |
    3489.830     1290     994.6       45    SwPowerCap   |=====================           |
    3540.735     1290     994.9       45    SwPowerCap   |=====================           |
    3590.804     1290     994.9       45    SwPowerCap   |=====================           |
    3641.712     1290     995.1       45    SwPowerCap   |=====================           |
    3691.893     1290     995.1       45    SwPowerCap   |=====================           |
    3742.801     1305     995.0       45    SwPowerCap   |=====================           |
    3793.010     1305     995.0       45    SwPowerCap   |=====================           |
Average Runtime: 1543.63 us
Average Throughput: 1424.58 TFLOP/s
```

```
Shape: 16384 * 16384 * 4096
Allocated device memory
Initialized device memory
Window: 3905.375 ms (77 samples @ 50.000 ms)
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3851 J (avg 986.3 W over window)
SM Clock: avg 1252.8 MHz sd 121.5 MHz min 1170 MHz max 1965 MHz
Power: avg 893.3 W min 246.423 W max 1016.02 W
Temp: avg 57.8 C min 41 C max 59 C
Throttle: SwPowerCap

Trace (77 samples):
        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - 1965 MHz)
       0.836     1965     246.4       41          none   |================================|
      58.497     1965     246.4       41          none   |================================|
     109.550     1425     329.5       52          none   |=======================         |
     160.477     1425     329.5       52          none   |=======================         |
     211.600     1200     409.0       53    SwPowerCap   |====================            |
     262.433     1200     409.0       53    SwPowerCap   |====================            |
     312.570     1200     472.8       55    SwPowerCap   |====================            |
     363.467     1200     472.8       55    SwPowerCap   |====================            |
     413.626     1230     567.7       55    SwPowerCap   |====================            |
     464.484     1230     567.7       55    SwPowerCap   |====================            |
     514.671     1282     646.9       57    SwPowerCap   |=====================           |
     565.501     1282     646.9       57    SwPowerCap   |=====================           |
     616.650     1222     721.2       57    SwPowerCap   |====================            |
     667.543     1222     721.2       57    SwPowerCap   |====================            |
     717.756     1170     793.3       57    SwPowerCap   |===================             |
     768.516     1170     793.3       57    SwPowerCap   |===================             |
     818.804     1230     866.4       58    SwPowerCap   |====================            |
     869.707     1230     866.4       58    SwPowerCap   |====================            |
     919.866     1230     941.3       58    SwPowerCap   |====================            |
     970.633     1230     941.3       58    SwPowerCap   |====================            |
    1021.111     1222    1015.2       58    SwPowerCap   |====================            |
    1071.947     1222    1015.2       58    SwPowerCap   |====================            |
    1122.070     1237    1016.0       59    SwPowerCap   |====================            |
    1172.976     1237    1016.0       59    SwPowerCap   |====================            |
    1223.292     1237    1003.9       59    SwPowerCap   |====================            |
    1274.128     1237    1003.9       59    SwPowerCap   |====================            |
    1324.284     1237     999.8       59    SwPowerCap   |====================            |
    1375.163     1237     999.8       59    SwPowerCap   |====================            |
    1425.626     1237     995.8       59    SwPowerCap   |====================            |
    1476.504     1237     995.8       59    SwPowerCap   |====================            |
    1526.870     1237     992.9       59    SwPowerCap   |====================            |
    1577.759     1237     992.9       59    SwPowerCap   |====================            |
    1628.062     1237     991.0       59    SwPowerCap   |====================            |
    1678.974     1237     991.0       59    SwPowerCap   |====================            |
    1729.098     1222     993.3       59    SwPowerCap   |====================            |
    1779.880     1222     993.3       59    SwPowerCap   |====================            |
    1830.112     1230     994.1       59    SwPowerCap   |====================            |
    1881.018     1230     994.1       59    SwPowerCap   |====================            |
    1931.119     1230     994.5       59    SwPowerCap   |====================            |
    1981.870     1230     994.5       59    SwPowerCap   |====================            |
    2031.998     1222     994.9       59    SwPowerCap   |====================            |
    2082.945     1222     994.9       59    SwPowerCap   |====================            |
    2133.190     1207     994.9       59    SwPowerCap   |====================            |
    2184.062     1207     994.9       59    SwPowerCap   |====================            |
    2234.245     1237     994.6       59    SwPowerCap   |====================            |
    2285.169     1237     994.6       59    SwPowerCap   |====================            |
    2335.325     1215     994.4       59    SwPowerCap   |====================            |
    2386.249     1215     994.4       59    SwPowerCap   |====================            |
    2436.494     1230     994.5       59    SwPowerCap   |====================            |
    2487.423     1230     994.5       59    SwPowerCap   |====================            |
    2537.874     1237     994.3       59    SwPowerCap   |====================            |
    2588.701     1237     994.3       59    SwPowerCap   |====================            |
    2638.982     1230     994.1       59    SwPowerCap   |====================            |
    2689.759     1230     994.1       59    SwPowerCap   |====================            |
    2740.880     1237     994.3       59    SwPowerCap   |====================            |
    2791.654     1237     994.3       59    SwPowerCap   |====================            |
    2842.003     1237     994.6       59    SwPowerCap   |====================            |
    2892.850     1237     994.6       59    SwPowerCap   |====================            |
    2943.099     1237     994.5       59    SwPowerCap   |====================            |
    2993.816     1230     994.2       59    SwPowerCap   |====================            |
    3043.931     1230     994.2       59    SwPowerCap   |====================            |
    3094.786     1237     994.3       59    SwPowerCap   |====================            |
    3145.046     1237     994.3       59    SwPowerCap   |====================            |
    3195.962     1237     994.9       59    SwPowerCap   |====================            |
    3246.398     1237     994.9       59    SwPowerCap   |====================            |
    3297.274     1230     995.0       59    SwPowerCap   |====================            |
    3347.629     1230     995.0       59    SwPowerCap   |====================            |
    3398.542     1230     994.9       59    SwPowerCap   |====================            |
    3448.842     1230     994.9       59    SwPowerCap   |====================            |
    3499.715     1215     995.2       59    SwPowerCap   |====================            |
    3550.868     1215     995.2       59    SwPowerCap   |====================            |
    3601.766     1237     995.2       59    SwPowerCap   |====================            |
    3652.036     1237     995.2       59    SwPowerCap   |====================            |
    3702.948     1230     995.4       59    SwPowerCap   |====================            |
    3753.332     1230     995.4       59    SwPowerCap   |====================            |
    3804.242     1237     995.2       59    SwPowerCap   |====================            |
    3854.510     1237     995.2       59    SwPowerCap   |====================            |
Average Runtime: 1555.49 us
Average Throughput: 1413.72 TFLOP/s
```

</details>
