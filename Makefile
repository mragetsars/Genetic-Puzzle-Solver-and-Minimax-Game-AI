.PHONY: test notebook export clean

test:
	python -m pytest -q

notebook:
	jupyter notebook notebooks/AI_CA2_810102576.ipynb

export:
	jupyter nbconvert --to html --output-dir reports notebooks/AI_CA2_810102576.ipynb

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d -name ".ipynb_checkpoints" -prune -exec rm -rf {} +
	rm -rf .pytest_cache data/generated_crops
