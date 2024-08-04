from setuptools import setup, find_packages

setup(
	name='anomaly-scout',
	version='0.1.0',
	packages=find_packages(),
	install_requires=['numpy', 'scikit-learn'],
	python_requires='>=3.8'
)