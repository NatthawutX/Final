import xml.etree.ElementTree as ET
import sys
import os

def create_yellow_state(current_state, next_state):
    yellow_state = ""
    for c, n in zip(current_state, next_state):
        if c in ('G', 'g') and n in ('r', 'R', 's'):
            yellow_state += 'y'
        else:
            yellow_state += c
    return yellow_state

def add_yellow_phases(xml_file, output_file, yellow_duration=3):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    modified_count = 0
    
    for tlLogic in root.findall('tlLogic'):
        phases = tlLogic.findall('phase')
        if not phases:
            continue
            
        # Check if yellow phases already exist to avoid double adding
        has_yellow = False
        for p in phases:
            if 'y' in p.get('state', '').lower():
                has_yellow = True
                break
                
        if has_yellow:
            print(f"tlLogic {tlLogic.get('id')} already has yellow phases. Skipping.")
            continue
            
        new_phases = []
        num_phases = len(phases)
        
        for i in range(num_phases):
            current_phase = phases[i]
            next_phase = phases[(i + 1) % num_phases]
            
            c_state = current_phase.get('state')
            n_state = next_phase.get('state')
            
            # Add the current green/red phase
            new_phases.append(current_phase)
            
            # Check if we need a yellow transition phase
            needs_yellow = False
            for c, n in zip(c_state, n_state):
                if c in ('G', 'g') and n in ('r', 'R', 's'):
                    needs_yellow = True
                    break
                    
            if needs_yellow:
                y_state = create_yellow_state(c_state, n_state)
                # Create a new element for the yellow phase
                y_phase = ET.Element('phase', {'duration': str(yellow_duration), 'state': y_state})
                # Add descriptive comments/names if the original had them
                if 'name' in current_phase.attrib:
                    y_phase.set('name', current_phase.get('name') + "_yellow")
                new_phases.append(y_phase)
                modified_count += 1
                
        # Replace the old phases with the new list
        for p in phases:
            tlLogic.remove(p)
            
        for p in new_phases:
            tlLogic.append(p)
            
    # Pretty print or standard write will collapse some tags, but SUMO handles it fine
    tree.write(output_file, encoding='UTF-8', xml_declaration=True)
    print(f"Successfully added {modified_count} yellow phases.")
    print(f"Saved modified network to {output_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Add yellow phases to SUMO network tlLogic.")
    parser.add_argument("--input", default="map.net.xml", help="Input network file")
    parser.add_argument("--output", default="map_with_yellow.net.xml", help="Output network file")
    parser.add_argument("--duration", type=int, default=3, help="Yellow phase duration (seconds)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)
        
    add_yellow_phases(args.input, args.output, args.duration)
