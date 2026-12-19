# Evidence provenance

These CSVs are privacy-minimized extracts of the user's board terminal captures. They retain source line numbers, timestamps or elapsed counters, and technical categories only. Full original logs remain private. All data were copied from the original observations; they were not generated or smoothed.

- `seasoning_v4_dashboard.csv`: terminal capture `粘贴的文本 (1)(20261217-160451).txt`, after line 3688 (recorded v4 installation PASS). All 198 complete dashboard snapshots. Source line points to the reported inference metric line. Session increments when OCR elapsed time resets. CPU/BPU percentage, capture FPS, inference FPS, latency and temperature are as displayed.
- `seasoning_v4_found_events.csv`: same capture, each observed `state=FOUND` transition. The reported category is the algorithm output, not ground truth.
- `seasoning_v4_voice_turns.csv`: same capture, all 15 logged local interaction turns; durations as reported, not acoustic measurements. Eight turns recorded TTS audio duration 0.00 s.
- `cloud_recipe_consultation.csv`: earlier terminal capture `粘贴的文本 (1)(20261217-144646).txt`, three logged cloud consultation route timings.
- `local_recipe_voice_summaries.csv`: same earlier capture, English and Chinese sessions with 16 and 15 logged local turns.
- `offline_test_results.txt`: independent local test rerun of the two supplied code snapshots on CPython 3.12.16, 18 December 2026. No RDK hardware or API call was used.

Original captures were obtained from the user's saved material. The numeric evidence represents the system version running in the logged sessions, not an independently repeated hardware benchmark. The final integrated source is now included with the board environment manifest. Full dependency locks/model hashes and any new hardware measurements remain unavailable.

- `final_source_core_tests.txt`: independent rerun of 60 recipe journeys, bridge and launcher simulations, and integrated v4 rule tests.
- `final_source_legacy_test_review.txt`: actual failed tests and environment-blocked socket case from the older test suites.
- `source_sha256.csv`: SHA-256 of unmodified files copied from the final board export.
