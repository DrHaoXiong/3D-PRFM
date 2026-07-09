rule toy_benchmark:
    output:
        config["paths"]["results_dir"] + "/toy.json"
    shell:
        "PYTHONPATH=src python3 -m rpfm benchmark --toy --output {output}"

