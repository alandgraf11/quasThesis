# shows the post-check log of all runs so far: python plot_post_check.py
import yaml
from utils.plotting import plot_post_check_log

if __name__ == '__main__':
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    plot_post_check_log(config['post_check']['log'], config)