import argparse
import json
import os
import sys

# Reconfigure stdout/stderr to replace unencodable characters in the console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(errors="replace")

from src.analyzer import analyze_single_comment, load_model

def main():
    parser = argparse.ArgumentParser(description="Support Radar AI Review Predictor CLI")
    parser.add_argument("--text", type=str, help="Customer review text to analyze")
    parser.add_argument("--json", action="store_true", help="Output only valid JSON results")
    args = parser.parse_args()
    
    try:
        classifier = load_model()
    except FileNotFoundError as e:
        print(str(e))
        sys.exit(1)

    
    # Mode 1: Command line argument
    if args.text is not None:
        result = analyze_single_comment(args.text, classifier)
        if args.json:
            # Output ONLY valid JSON string
            print(json.dumps(result, ensure_ascii=False))
        else:
            print("=== SUPPORT RADAR AI ANALYSIS ===")
            print(f"input_text     : {result['input_text']}")
            print(f"sentiment      : {result['sentiment']}")
            print(f"confidence     : {result['confidence']:.4f}")
            print(f"primary_topic  : {result['primary_topic']}")
            print(f"matched_topics : {result['matched_topics']}")
            print(f"urgency_score  : {result['urgency_score']}")
            print(f"priority_level : {result['priority_level']}")
            print(f"draft_response : {result['draft_response']}")
            print("=================================")
            
    # Mode 2: Interactive loop
    else:
        if args.json:
            print("Error: JSON output mode is only supported with --text argument.", file=sys.stderr)
            sys.exit(1)
            
        print("=== SUPPORT RADAR AI CLI INTERAKTİF MOD ===")
        print("Model başarıyla yüklendi. Çıkmak için 'q' yazabilirsiniz.\n")
        
        while True:
            try:
                # The exact prompt requested by the user
                text = input("Lütfen test etmek istediğiniz yorumu girin (çıkmak için 'q' yazın): ")
                if text.strip().lower() == "q":
                    print("Görüşmek üzere!")
                    break
                if not text.strip():
                    continue
                    
                result = analyze_single_comment(text, classifier)
                print("\n--- Analiz Sonuçları ---")
                print(f"input_text     : {result['input_text']}")
                print(f"sentiment      : {result['sentiment']}")
                print(f"confidence     : {result['confidence']:.4f}")
                print(f"primary_topic  : {result['primary_topic']}")
                print(f"matched_topics : {result['matched_topics']}")
                print(f"urgency_score  : {result['urgency_score']}")
                print(f"priority_level : {result['priority_level']}")
                print(f"draft_response : {result['draft_response']}")
                print("-" * 50 + "\n")
            except (KeyboardInterrupt, EOFError):
                print("\nGörüşmek üzere!")
                break

if __name__ == "__main__":
    main()
