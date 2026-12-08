"""
Parse merged_transcripts.csv using spaCy's en_core_web_sm model.
Handles tokenization mismatches between CSV tokens and spaCy tokens.
"""

import pandas as pd
import spacy
import re
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import argparse
import os


def normalize_token(token: str) -> str:
    """Normalize token for comparison (remove punctuation, lowercase).
    Keeps only alphanumeric characters and apostrophes."""
    normalized = re.sub(r'[^\w\']', '', token.lower())
    return normalized


def match_csv_tokens_to_spacy(
    csv_tokens: List[str],
    csv_token_text: str,
    spacy_doc
) -> List[Dict]:
    """
    Match CSV tokens to spaCy tokens, handling tokenization mismatches.
    
    Uses a greedy matching algorithm that:
    1. Tries to find CSV tokens in the spaCy tokenized text
    2. Falls back to normalized text matching
    3. Uses sequential matching as last resort
    
    Args:
        csv_tokens: List of token strings from CSV
        csv_token_text: Full text of the utterance
        spacy_doc: spaCy Doc object
    
    Returns:
        List of dictionaries mapping CSV tokens to spaCy token indices and annotations
    """
    matches = []
    spacy_tokens = list(spacy_doc)
    
    # Track which spaCy tokens have been matched
    matched_spacy_indices = set()
    spacy_token_ptr = 0  # Pointer for sequential matching fallback
    
    for csv_token in csv_tokens:
        # Handle NaN/None values from pandas
        if pd.isna(csv_token) or csv_token is None:
            csv_token_clean = ""
        else:
            csv_token_clean = str(csv_token).strip()
        
        # Skip empty tokens
        if not csv_token_clean:
            matches.append({
                'csv_token': csv_token_clean,
                'spacy_matches': [{
                    'spacy_token_idx': None,
                    'spacy_token_text': None,
                    'spacy_token_lemma': None,
                    'spacy_pos': None,
                    'spacy_tag': None,
                    'spacy_dep': None,
                    'spacy_is_alpha': None,
                    'spacy_is_stop': None,
                    'spacy_is_punct': None,
                    'spacy_shape': None,
                }]
            })
            continue
        
        csv_token_normalized = normalize_token(csv_token_clean)
        
        matched_spacy_idx = None
        
        # Strategy 1: Try to find exact match in remaining unmatched spaCy tokens
        # Prioritize matching word parts over punctuation
        if csv_token_normalized:  # Only try matching if there's a word part
            # First pass: try to match word parts, skipping punctuation tokens
            for i in range(spacy_token_ptr, len(spacy_tokens)):
                if i in matched_spacy_indices:
                    continue
                
                spacy_token = spacy_tokens[i]
                
                # Skip pure punctuation tokens in spaCy when matching word/numeric tokens from CSV
                # (only skip if CSV token starts with a word/numeric character)
                if csv_token_normalized and spacy_token.is_punct:
                    if csv_token_clean and csv_token_clean[0].isalnum():
                        continue
                
                # Skip space tokens when matching non-space tokens
                if csv_token_normalized and spacy_token.text.isspace():
                    continue
                
                spacy_text_normalized = normalize_token(spacy_token.text)
                spacy_word_part = normalize_token(spacy_token.text)
                
                # Match word parts first (this handles "Oh," matching "Oh")
                if csv_token_normalized and spacy_word_part and csv_token_normalized == spacy_word_part:
                    matched_spacy_idx = i
                    matched_spacy_indices.add(i)
                    break
                
                # Exact normalized match (full token match)
                if csv_token_normalized == spacy_text_normalized:
                    matched_spacy_idx = i
                    matched_spacy_indices.add(i)
                    break
                
                # Check if CSV token matches when we combine multiple spaCy tokens
                # (e.g., CSV has "don't" but spaCy has ["do", "n't"])
                combined_text = ""
                for j in range(i, min(i + 3, len(spacy_tokens))):  # Try combining up to 3 tokens
                    if j in matched_spacy_indices:
                        break
                    combined_text += spacy_tokens[j].text
                    combined_normalized = normalize_token(combined_text)
                    if csv_token_normalized == combined_normalized:
                        matched_spacy_idx = i  # Use first token of the combination
                        # Mark all tokens in combination as matched
                        for k in range(i, j + 1):
                            matched_spacy_indices.add(k)
                        break
                if matched_spacy_idx is not None:
                    break
        
        # Strategy 2: If no match found, try substring matching on word parts
        if matched_spacy_idx is None and csv_token_normalized:
            best_match_idx = None
            best_similarity = 0
            
            for i in range(spacy_token_ptr, len(spacy_tokens)):
                if i in matched_spacy_indices:
                    continue
                
                spacy_token = spacy_tokens[i]
                
                # Prefer matching word tokens over punctuation
                if csv_token_normalized and spacy_token.is_punct:
                    continue
                
                # Skip space tokens when matching non-space tokens
                if csv_token_normalized and spacy_token.text.isspace():
                    continue
                
                spacy_text_normalized = normalize_token(spacy_token.text)
                spacy_word_part = normalize_token(spacy_token.text)
                
                # Calculate similarity on word parts
                if csv_token_normalized and spacy_word_part:
                    # Check if word parts match
                    if csv_token_normalized == spacy_word_part:
                        best_match_idx = i
                        best_similarity = 1.0
                        break
                    # Check if one contains the other
                    elif csv_token_normalized in spacy_word_part:
                        similarity = len(csv_token_normalized) / len(spacy_word_part)
                    elif spacy_word_part in csv_token_normalized:
                        similarity = len(spacy_word_part) / len(csv_token_normalized)
                    else:
                        # Calculate Jaccard similarity on character sets
                        set1 = set(csv_token_normalized)
                        set2 = set(spacy_word_part)
                        if set1 or set2:
                            similarity = len(set1 & set2) / len(set1 | set2)
                        else:
                            similarity = 0
                    
                    if similarity > best_similarity and similarity > 0.6:
                        best_similarity = similarity
                        best_match_idx = i
            
            if best_match_idx is not None:
                matched_spacy_idx = best_match_idx
                matched_spacy_indices.add(best_match_idx)
        
        # Strategy 3: Sequential fallback - use next unmatched spaCy token
        # But prefer word tokens over punctuation when CSV token has a word part
        if matched_spacy_idx is None:
            if csv_token_normalized:
                # For word/numeric tokens, skip punctuation and spaces in sequential matching
                temp_ptr = spacy_token_ptr
                while temp_ptr < len(spacy_tokens):
                    if temp_ptr in matched_spacy_indices:
                        temp_ptr += 1
                        continue
                    spacy_token = spacy_tokens[temp_ptr]
                    # Skip punctuation and space tokens
                    if not spacy_token.is_punct and not spacy_token.text.isspace():
                        matched_spacy_idx = temp_ptr
                        matched_spacy_indices.add(temp_ptr)
                        spacy_token_ptr = temp_ptr + 1
                        break
                    temp_ptr += 1
            else:
                # For pure punctuation, use sequential matching as-is
                while spacy_token_ptr < len(spacy_tokens) and spacy_token_ptr in matched_spacy_indices:
                    spacy_token_ptr += 1
                if spacy_token_ptr < len(spacy_tokens):
                    matched_spacy_idx = spacy_token_ptr
                    matched_spacy_indices.add(spacy_token_ptr)
                    spacy_token_ptr += 1
        
        # Extract spaCy annotations
        if matched_spacy_idx is not None and matched_spacy_idx < len(spacy_tokens):
            token = spacy_tokens[matched_spacy_idx]
            spacy_annotation = {
                'spacy_token_idx': matched_spacy_idx,
                'spacy_token_text': token.text,
                'spacy_token_lemma': token.lemma_,
                'spacy_pos': token.pos_,
                'spacy_tag': token.tag_,
                'spacy_dep': token.dep_,
                'spacy_is_alpha': token.is_alpha,
                'spacy_is_stop': token.is_stop,
                'spacy_is_punct': token.is_punct,
                'spacy_shape': token.shape_,
            }
        else:
            spacy_annotation = {
                'spacy_token_idx': None,
                'spacy_token_text': None,
                'spacy_token_lemma': None,
                'spacy_pos': None,
                'spacy_tag': None,
                'spacy_dep': None,
                'spacy_is_alpha': None,
                'spacy_is_stop': None,
                'spacy_is_punct': None,
                'spacy_shape': None,
            }
        
        matches.append({
            'csv_token': csv_token_clean,
            'spacy_matches': [spacy_annotation]
        })
    
    return matches


def process_utterance_group(
    group_df: pd.DataFrame,
    nlp: spacy.Language
) -> pd.DataFrame:
    """
    Process a group of rows (same utterance) with spaCy.
    
    Args:
        group_df: DataFrame containing rows for a single utterance
        nlp: spaCy language model
    
    Returns:
        DataFrame with spaCy annotations added
    """
    if group_df.empty:
        return group_df
    
    # Get the utterance text
    utterance = group_df.iloc[0]['utterance']
    
    # Handle NaN/None utterance
    if pd.isna(utterance) or utterance is None:
        utterance = ""
    
    # Strip leading/trailing whitespace to avoid matching space tokens
    utterance = str(utterance).strip()
    
    # Get all tokens for this utterance
    csv_tokens = group_df['token'].tolist()
    
    # Process with spaCy
    try:
        if not utterance:
            # Empty utterance, skip spaCy processing
            raise ValueError("Empty utterance")
        spacy_doc = nlp(utterance)
    except Exception as e:
        print(f"Error processing utterance '{utterance}': {e}")
        # Add empty spaCy columns
        for col in ['spacy_token_idx', 'spacy_token_text', 'spacy_token_lemma', 
                   'spacy_pos', 'spacy_tag', 'spacy_dep', 'spacy_is_alpha', 
                   'spacy_is_stop', 'spacy_is_punct', 'spacy_shape']:
            group_df[col] = None
        return group_df
    
    # Match CSV tokens to spaCy tokens
    matches = match_csv_tokens_to_spacy(csv_tokens, utterance, spacy_doc)
    
    # Add spaCy annotations to DataFrame
    # For each CSV token, take the first matching spaCy token's annotations
    spacy_data = {
        'spacy_token_idx': [],
        'spacy_token_text': [],
        'spacy_token_lemma': [],
        'spacy_pos': [],
        'spacy_tag': [],
        'spacy_dep': [],
        'spacy_is_alpha': [],
        'spacy_is_stop': [],
        'spacy_is_punct': [],
        'spacy_shape': [],
    }
    
    for match in matches:
        if match['spacy_matches'] and match['spacy_matches'][0]['spacy_token_idx'] is not None:
            first_match = match['spacy_matches'][0]
            spacy_data['spacy_token_idx'].append(first_match['spacy_token_idx'])
            spacy_data['spacy_token_text'].append(first_match['spacy_token_text'])
            spacy_data['spacy_token_lemma'].append(first_match['spacy_token_lemma'])
            spacy_data['spacy_pos'].append(first_match['spacy_pos'])
            spacy_data['spacy_tag'].append(first_match['spacy_tag'])
            spacy_data['spacy_dep'].append(first_match['spacy_dep'])
            spacy_data['spacy_is_alpha'].append(first_match['spacy_is_alpha'])
            spacy_data['spacy_is_stop'].append(first_match['spacy_is_stop'])
            spacy_data['spacy_is_punct'].append(first_match['spacy_is_punct'])
            spacy_data['spacy_shape'].append(first_match['spacy_shape'])
        else:
            # No match found
            for key in spacy_data:
                spacy_data[key].append(None)
    
    # Add columns to DataFrame
    for key, values in spacy_data.items():
        group_df[key] = values
    
    return group_df


def parse_merged_transcripts(
    input_csv: str,
    output_csv: str,
    chunk_size: int = 10000,
    batch_size: int = 1000
):
    """
    Parse merged_transcripts.csv using spaCy.
    
    Args:
        input_csv: Path to input CSV file
        output_csv: Path to output CSV file with spaCy annotations
        chunk_size: Number of rows to process at a time
        batch_size: Batch size for spaCy processing
    """
    print(f"Loading spaCy model 'en_core_web_sm'...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("Error: spaCy model 'en_core_web_sm' not found.")
        print("Please install it with: python -m spacy download en_core_web_sm")
        return
    
    # Disable unnecessary pipeline components for speed
    # nlp.disable_pipes("ner", "parser")  # Uncomment if you don't need dependencies
    
    print(f"Reading CSV file: {input_csv}")
    
    # Process in chunks to handle large files
    all_results = []
    total_rows = 0
    
    # First, count total rows for progress bar
    print("Counting rows...")
    for chunk in pd.read_csv(input_csv, chunksize=chunk_size):
        total_rows += len(chunk)
    
    print(f"Total rows: {total_rows}")
    print("Processing with spaCy...")
    
    # Process chunks
    processed_rows = 0
    for chunk in tqdm(pd.read_csv(input_csv, chunksize=chunk_size), 
                     total=(total_rows // chunk_size) + 1,
                     desc="Processing chunks"):
        
        # Group by utterance (video_id + utterance_id)
        chunk['group_key'] = chunk['video_id'].astype(str) + '_' + chunk['utterance_id'].astype(str)
        
        # Process each utterance group
        processed_groups = []
        for group_key, group_df in chunk.groupby('group_key'):
            processed_group = process_utterance_group(group_df, nlp)
            processed_groups.append(processed_group)
        
        if processed_groups:
            processed_chunk = pd.concat(processed_groups, ignore_index=True)
            # Remove temporary group_key column
            processed_chunk = processed_chunk.drop(columns=['group_key'])
            all_results.append(processed_chunk)
        
        processed_rows += len(chunk)
    
    print("Combining results...")
    final_df = pd.concat(all_results, ignore_index=True)
    
    print(f"Writing output to: {output_csv}")
    os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else '.', exist_ok=True)
    final_df.to_csv(output_csv, index=False)
    
    print(f"Done! Processed {len(final_df)} rows.")
    print(f"Output saved to: {output_csv}")


def main():
    from bvtx.common import layout

    parser = argparse.ArgumentParser(description="Annotate merged_transcripts.csv with spaCy en_core_web_sm")
    parser.add_argument("--out", required=True, help="pipeline output dir")
    parser.add_argument("--input", help="default: <out>/merged_transcripts.csv")
    parser.add_argument("--output", help="default: <out>/merged_transcripts_parsed.csv")
    parser.add_argument("--chunk-size", type=int, default=10000, help="rows processed at a time")
    parser.add_argument("--batch-size", type=int, default=1000, help="spaCy nlp.pipe batch size")
    args = parser.parse_args()
    L = layout(args.out)
    parse_merged_transcripts(
        input_csv=str(args.input or L.combined),
        output_csv=str(args.output or L.parsed),
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
