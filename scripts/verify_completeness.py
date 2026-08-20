import json
from pathlib import Path

def verify_completeness(version: str = "v6"):
    base_dir = Path(__file__).parent.parent
    json_path = base_dir / "data" / "results" / "pipeline" / f"pipeline_results_{version}.json"

    if not json_path.exists():
        print(f"File not found: {json_path}")
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = data.get("results", [])
    new_events_buffer = data.get("new_events_buffer", [])
    final_timeline = data.get("final_timeline", [])

    print(f"--- Counts ---")
    print(f"Consolidated Matches (Results): {len(results)}")
    print(f"New Events Buffer: {len(new_events_buffer)}")
    print(f"Final Timeline: {len(final_timeline)}")

    # Sets of IDs
    results_ids = {r["target_pericope_id"] for r in results}
    new_event_ids = {ne["id"] for ne in new_events_buffer}
    
    final_timeline_ids = set()
    for item in final_timeline:
        # Determine ID based on type
        if "target_pericope_id" in item:
            final_timeline_ids.add(item["target_pericope_id"])
        elif "id" in item:
            final_timeline_ids.add(item["id"])
            
    # Verification
    print("\n--- Verification ---")
    
    # Check 1: Are all Results in Timeline?
    missing_results = results_ids - final_timeline_ids
    if not missing_results:
        print("[OK] All Consolidated Matches are in the Final Timeline.")
    else:
        print(f"[FAIL] {len(missing_results)} Consolidated Matches missing from Timeline:")
        for mid in missing_results:
            print(f"  - {mid}")

    # Check 2: Are all New Events in Timeline?
    missing_new_events = new_event_ids - final_timeline_ids
    if not missing_new_events:
        print("[OK] All New Events are in the Final Timeline.")
    else:
        print(f"[FAIL] {len(missing_new_events)} New Events missing from Timeline:")
        for nid in missing_new_events:
            print(f"  - {nid}")
            
    # Check 3: Duplicates
    if len(final_timeline) != len(results) + len(new_events_buffer):
         print(f"\n[NOTE] Timeline Length ({len(final_timeline)}) != Results ({len(results)}) + New Events ({len(new_events_buffer)})")
         print("This suggests duplication or extra items if Timeline > Sum, or missing items if Timeline < Sum.")
         diff = len(final_timeline) - (len(results) + len(new_events_buffer))
         print(f"Difference: {diff}")

if __name__ == "__main__":
    import sys
    verify_completeness(sys.argv[1] if len(sys.argv) > 1 else "v6")
