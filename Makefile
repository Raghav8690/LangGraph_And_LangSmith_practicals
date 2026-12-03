.PHONY: help dev run backend frontend build prod install test

.DEFAULT_GOAL := help

help dev run backend frontend build prod install test:
	$(MAKE) -C practical_09 $@
