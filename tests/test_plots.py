from tradingorchrl.plots import plot_frontier,plot_convergence
import xml.etree.ElementTree as ET

def test_svg_reports(tmp_path):
    p=tmp_path/"frontier.svg"
    plot_frontier(p,[dict(policy="a&b",mean_es_bps=1.,mean_economic_cost_bps=2.)])
    ET.parse(p)
    q=tmp_path/"convergence.svg"
    plot_convergence(q,[dict(policy="E5_rl",**{"lambda":0.},total_training_episodes=0,optimality_gap_bps=2.)])
    ET.parse(q)
