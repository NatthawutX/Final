import os
import sys
import argparse
import pandas as pd
from collections import defaultdict

# Add SUMO tools to path
if 'SUMO_HOME' in os.environ:
    sys.path.insert(0, os.path.join(os.environ['SUMO_HOME'], 'tools'))
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci
import sumolib

# Global settings
SUMO_BINARY = sumolib.checkBinary("sumo-gui")  # Use sumo-gui for visual, sumo for fast headless execution
SUMO_CFG = "map.sumocfg"
SIM_DURATION = 3600  # 1 hour

def get_controlled_tls():
    """Retrieve all traffic lights in the network."""
    net = sumolib.net.readNet("map.net.xml")
    return [tl.getID() for tl in net.getTrafficLights()]

def run_fixed_time(gui=False):
    """Run the simulation with Traci but using SUMO's internal fixed-time control.
       We enforce a 30s green + 3s yellow cycle via TraCI if needed, or just let 
       the default modified tlLogic handle it. Since the user asked for a 30s baseline,
       we will override the traffic light program dynamically to ensure 30s green.
    """
    cmd = [sumolib.checkBinary("sumo-gui") if gui else SUMO_BINARY, "-c", SUMO_CFG]
    traci.start(cmd)
    
    tls_ids = traci.trafficlight.getIDList()
    
    # Store metrics DataFrames
    metrics = []

    # Inject 30s green program for all traffic lights
    for tls_id in tls_ids:
        # Get current logic
        logics = traci.trafficlight.getAllProgramLogics(tls_id)
        if not logics:
            continue
        
        logic = logics[0]
        new_phases = []
        for phase in logic.phases:
            # If it's a green phase (contains 'G' or 'g')
            if 'G' in phase.state or 'g' in phase.state:
                parsed_phase = traci.trafficlight.Phase(30, phase.state, phase.minDur, phase.maxDur, phase.name)
            # If it's a yellow phase (contains 'y')
            elif 'y' in phase.state or 'Y' in phase.state:
                parsed_phase = traci.trafficlight.Phase(3, phase.state, phase.minDur, phase.maxDur, phase.name)
            else:
                parsed_phase = traci.trafficlight.Phase(phase.duration, phase.state, phase.minDur, phase.maxDur, phase.name)
            new_phases.append(parsed_phase)
            
        new_logic = traci.trafficlight.Logic(logic.programID, logic.type, logic.currentPhaseIndex, new_phases)
        traci.trafficlight.setProgramLogic(tls_id, new_logic)

    step = 0
    arrived_vehicles = set()
    
    # Track unique vehicles that passed through each intersection
    passed_vehicles = {tls_id: set() for tls_id in tls_ids}
    
    # Pre-calculate controlled lanes and outgoing lanes 
    # to know when a car has passed the intersection
    tls_lanes = {}
    for tls_id in tls_ids:
        incoming = set()
        outgoing = set()
        try:
            for link in traci.trafficlight.getControlledLinks(tls_id):
                if link:
                    incoming.add(link[0][0])
                    outgoing.add(link[0][1])
            tls_lanes[tls_id] = {'in': incoming, 'out': outgoing}
        except:
            tls_lanes[tls_id] = {'in': set(), 'out': set()}
            
    while step < SIM_DURATION:
        traci.simulationStep()
        
        # Track globally arrived vehicles for throughput
        for vid in traci.simulation.getArrivedIDList():
            arrived_vehicles.add(vid)
            
        # Track vehicles passing each intersection
        # A vehicle 'passes' if it is currently on an 'out' lane 
        for tls_id, lanes in tls_lanes.items():
            for out_lane in lanes['out']:
                for vid in traci.lane.getLastStepVehicleIDs(out_lane):
                    passed_vehicles[tls_id].add(vid)
        
        # Collect Metrics every 60 seconds
        if step > 0 and step % 60 == 0:
            for tls_id in tls_ids:
                incoming_lanes = tls_lanes[tls_id]['in']
                
                total_wait = 0
                total_queue = 0
                for lane in incoming_lanes:
                    total_wait += traci.lane.getWaitingTime(lane)
                    total_queue += traci.lane.getLastStepHaltingNumber(lane)
                    
                # Cumulative throughput for this intersection up to this step
                throughput = len(passed_vehicles[tls_id])
                    
                metrics.append({
                    "step": step,
                    "tls_id": tls_id,
                    "total_waiting_time": total_wait,
                    "queue_length": total_queue,
                    "throughput": throughput
                })
        step += 1
        
    traci.close()
    
    # Save Metrics
    if metrics:
        df = pd.DataFrame(metrics)
        df.to_csv("baseline_metrics.csv", index=False)
        print("Baseline simulation finished. Metrics saved to baseline_metrics.csv")
        
        #print(f"\nTotal Throughput (Globally Arrived Vehicles): {len(arrived_vehicles)}")
        
        print("\n--- Summary (Average wait/queue and Final Throughput over 1 hour) ---")
        summary_wait_queue = df.groupby("tls_id")[['total_waiting_time', 'queue_length']].mean()
        # Max throughput is the final cumulative throughput at the end of the hour
        summary_throughput = df.groupby("tls_id")[['throughput']].max()
        
        summary = pd.concat([summary_wait_queue, summary_throughput], axis=1)
        print(summary)
    else:
        print("No metrics collected.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Baseline Fixed-Time Control")
    parser.add_argument("--gui", action="store_true", help="Run with SUMO GUI")
    args = parser.parse_args()
    
    run_fixed_time(gui=args.gui)
