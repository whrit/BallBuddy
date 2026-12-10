# Automated matching
courtalpha-match consumes JSON arrays of normalized schedule games
(league, game_id, home, away, start), Odds events (league, event_id, home, away,
start, offers:[market,outcome,line]), and contracts (league,ticker,home,away,
start,market,outcome,line,rules_primary,rules_secondary). Market names are h2h,
spreads, totals; outcomes home/away or over/under. Spread is the named team's
handicap; totals are the exact threshold. Supply JSON rules mapping SHA-256
rule_hash to binary_identical ONLY after settlement equivalence review.
Optional aliases are league-scoped maps of normalized names to canonical
normalized names. No fuzzy matching. Timezones mandatory, 30-minute tolerance.
The output JSON contains matches and quarantine; no silent ambiguous matches.

courtalpha-discover --config examples/discovery_config.json --output data/mappings.json
--once uses NBA scoreboard / CBBD games, Odds API and Kalshi series catalog.
Configure leagues, NCAA season, bookmakers and aliases; series is deliberately
empty until live schemas are inspected. Each series entry requires league,
series_ticker, title_regex (named groups home, away, date; explicit ISO date),
primary_rules_regex and secondary_rules_regex (fullmatch, reviewed settlement
equivalence). Only winner markets are discovered from raw provider titles
and exact YES team subtitle. This conservative adapter will quarantine formats
without reliable explicit date/home/away, including ambiguous abbreviations.
Some real series may need a new structured-event adapter based on official
metadata. Do not use broad regex wildcards for settlement approval.
Only verified templates can generate new mappings automatically; no per-market
approval is necessary for the matcher, but execution additionally requires an
explicit ticker allowlist. Raw provider fixtures have not been tested here.
