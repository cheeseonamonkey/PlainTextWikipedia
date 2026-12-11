# FETCH-LOG — final 26 languages (fetch26.py)

One line per completed language. Recovery: a language counts as done iff store/<key>/pack-manifest.json verifies; this log is the human-readable map.

- romanian | source=huggingface parquet | articles=549266 | canonical=1260569837 | packed=304050569 | blocks=7 | cap=73400320 | pack_seconds=1078 | total_seconds=1106 | gate={'manifest': 549266, 'facets': 549266} | verified ✓
- turkish | FAILED | RuntimeError: segment /home/hatch/t/ptw-fetch/turkish/articles.parquet.part0 size 105691456 != 339458275
- turkish | source=kaggle parquet | articles=701576 | canonical=1433520924 | packed=346127609 | blocks=8 | cap=73400320 | pack_seconds=1243 | total_seconds=2108 | gate={'manifest': 701576, 'facets': 701576} | verified ✓
- finnish | source=kaggle parquet | articles=626113 | canonical=1496949573 | packed=392940458 | blocks=8 | cap=73400320 | pack_seconds=1442 | total_seconds=1500 | gate={'facets': 626113} | verified ✓
- spanish | source=huggingface txt.gz | articles=2070348 | canonical=8007804985 | packed=1994895290 | blocks=29 | cap=73400320 | pack_seconds=1104 | total_seconds=1252 | gate={} | verified ✓
- indonesian | source=kaggle parquet | articles=794532 | canonical=1727929532 | packed=425974363 | blocks=8 | cap=73400320 | pack_seconds=1363 | total_seconds=2058 | gate={'facets': 794532} | verified ✓
- vietnamese | source=kaggle parquet | articles=1304751 | canonical=2070404104 | packed=406693788 | blocks=8 | cap=73400320 | pack_seconds=1478 | total_seconds=2300 | gate={'manifest': 1304751, 'facets': 1304751} | verified ✓
- serbian | source=kaggle parquet | articles=709216 | canonical=4293650734 | packed=400219021 | blocks=8 | cap=73400320 | pack_seconds=2822 | total_seconds=3495 | gate={'manifest': 709216, 'facets': 709216} | verified ✓
- hungarian | source=kaggle parquet | articles=574744 | canonical=2073859170 | packed=532572265 | blocks=12 | cap=73400320 | pack_seconds=1766 | total_seconds=2791 | gate={'manifest': 574744, 'facets': 574744} | verified ✓
- hebrew | FAILED | RuntimeError: hebrew: canon-parquet failed: Traceback (most recent call last):
  File "/home/hatch/workspace/plaintext-wikipedia-portal/fetch26.py", line 482, in <module>
    main()
  File "/home/hatch/workspace/plaintext-wikipedia-portal/fetch26.py", line 459, in main
    print(json.dumps(list(canon_parquet(args[1], args[2], args[3]))))
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/hatch/workspace/plaintext-wikipedia-portal/fetch26.py", line 246, in canon_parquet
    "url": r["article_url"], "offset": off,
           ~^^^^^^^^^^^^^^^
KeyError: 'article_url'

- NOTE segments experiment (2026-12-11): hungarian packed with 6 segments -> 1.174 MB/s (2073859170 B / 1766 s). 4-segment cohort this run: romanian 1.169, turkish 1.153, finnish 1.038, indonesian 1.268, vietnamese 1.401, serbian 1.521 MB/s (mean 1.258). 6 segments is NOT >10% faster -> reverted to 4 for the rest of the run.
- NOTE hebrew (2026-12-11): kaggle parquet is a stripped export (columns text/title/source_file/source_ordinal, no article_url, 832645658 B) while the HF parquet is the full export (2852492335 B). fetch26 now schema-checks the parquet and falls back to the HF copy when article_url is missing; canon-parquet also tolerates a missing article_url (url=None) as a last resort.
- hebrew | source=huggingface parquet | articles=395778 | canonical=2570005116 | packed=527358206 | blocks=8 | cap=73400320 | pack_seconds=2272 | total_seconds=3496 | gate={'facets': 395778} | verified ✓
- persian | source=kaggle parquet | articles=1093898 | canonical=2730916380 | packed=439217007 | blocks=8 | cap=73400320 | pack_seconds=2144 | total_seconds=3269 | gate={'manifest': 1093898, 'facets': 1093898} | verified ✓
- czech | source=kaggle parquet | articles=599162 | canonical=2097021192 | packed=553888248 | blocks=8 | cap=73400320 | pack_seconds=1783 | total_seconds=1849 | gate={'manifest': 599162, 'facets': 599162} | verified ✓
- korean | source=kaggle parquet | articles=765873 | canonical=2411626635 | packed=590453164 | blocks=11 | cap=73400320 | pack_seconds=1873 | total_seconds=2148 | gate={'facets': 765873} | verified ✓
- catalan | source=kaggle parquet | articles=804935 | canonical=2582809436 | packed=650188093 | blocks=12 | cap=73400320 | pack_seconds=2145 | total_seconds=2205 | gate={'manifest': 804935, 'facets': 804935} | verified ✓
- swedish | source=kaggle parquet | articles=2628260 | canonical=2579616334 | packed=494191548 | blocks=8 | cap=73400320 | pack_seconds=1964 | total_seconds=3196 | gate={'manifest': 2628260, 'facets': 2628260} | verified ✓
- arabic | FAILED | URLError: <urlopen error [SSL: WRONG_VERSION_NUMBER] wrong version number (_ssl.c:1000)>
