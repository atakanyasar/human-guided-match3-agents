.PHONY: check run

check:
	python3 scripts/check.py

run:
	python3 backend/server.py
