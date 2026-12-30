How the Night & Day model was made. LAB = folder with the minute data of all US stocks (one table a month) and the results.
  night2.py, day2.py      build the two tables: one row for every stock and day, facts known at that moment, what it did next (crashes, late openings and vanished stocks included)
  night_ml2.py, day_ml2.py   learn on all earlier years, predict the next year, one year after the other
  rep2.py, drep2.py, single.py, live.py, final.py   what the picks earned after costs, sizes, night and day together
  train_final.py, export.py  the models the bot uses (all years to March 2026, average of three), turned into plain numbers: backend/night_model.npz
Plans, written before each test, with the results: ../PREREG29-51.txt. Summary: ../../docs_edge_search.txt sections 25-29.
January 2027 (written 30 December 2026): the day model learned 2026 too. jan1.py puts Yahoo's bars of April to 22 December under the minute data and teaches three models, exp.py puts them into night_model.npz (the night part stays as it was).
  Checked on October to December 2026 with a model that had stopped learning in September: same order to 0.94, picks not worse. Plan and numbers: ../PREREG81-89.txt, round 100.
