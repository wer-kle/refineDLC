from setuptools import setup, find_packages

setup(
    name='RefineDLC',
    version='0.1.0',
    description='refineDLC: Advanced Post-Processing Pipeline for DeepLabCut Outputs',
    author='Weronika Klecel, Hadley Rahael and Samantha A. Brooks',
    python_requires='>=3.10',
    packages=find_packages(),
    install_requires=[
        'pandas>=1.5',
        'numpy>=1.23',
        'scipy>=1.9',
        'matplotlib>=3.6',
        'statsmodels>=0.13',
    ],
    entry_points={
        'console_scripts': [
            'refinedlc-clean=refinedlc.clean_coordinates:main',
            'refinedlc-likelihood=refinedlc.likelihood_filter:main',
            'refinedlc-position=refinedlc.position_filter:main',
            'refinedlc-interpolate=refinedlc.interpolate:main',
            'refinedlc-plot-trajectories=refinedlc.plot_trajectories:main',
            'refinedlc-plot-displacements=refinedlc.plot_displacements:main',
        ]
    },
)
