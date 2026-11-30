#!/usr/bin/env python3
"""Standalone MeTDDI/iACRM inference from CSV columns smilesa,smilesb.

Requires trained two-class weights (best.h5), token_id.json, and original
model/featurization modules. Does NOT import train.py, use training data,
load pretraining weights, train, evaluate metrics, or select checkpoints.
Optional config.json supplies network dropout/seed and verifies tokenizer.
"""
import os
for k,v in {'TF_CPP_MIN_LOG_LEVEL':'2','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}.items(): os.environ.setdefault(k,v)
import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem

log=logging.getLogger('MeTDDI-inference')
FEATURE_KEYS=['molecule_sequence1','molecule_sequence2','adj_matrix1','adj_matrix2','dist_matrix1','dist_matrix2','atom_features1','atom_features2','adjoin_matrix1_atom','adjoin_matrix2_atom','dist_matrix1_atom','dist_matrix2_atom','atom_match_matrix1','atom_match_matrix2','sum_atoms1','sum_atoms2']

import model as core
from model import load_csv, swap_ab, build_map, dataset, build_model

def predict(model,frame,tokenizer,mol_map,batch_size):
    if not len(frame): return np.empty(0,dtype=float)
    ds=dataset(frame,tokenizer,mol_map,batch_size,row_ids=True)
    ids=[]; probs=[]
    for inputs,row_ids in ds:
        pred=np.asarray(model(inputs,training=False))
        if pred.ndim!=2 or pred.shape[1]!=2: raise RuntimeError(f'Expected binary 2-softmax predictions, got {pred.shape}')
        ids.extend(np.asarray(row_ids).ravel().tolist()); probs.extend(pred[:,1].tolist())
    ids=np.asarray(ids,dtype=int); probs=np.asarray(probs,dtype=float)
    if len(ids)!=len(frame) or not np.array_equal(np.sort(ids),np.arange(len(frame))) or not np.isfinite(probs).all():
        raise RuntimeError('Invalid prediction row mapping or probabilities')
    result=np.empty(len(frame),dtype=float); result[ids]=probs
    return result


def select_direction(frame,seed):
    """Stable, input-order-invariant single-direction selection by canonical SMILES pair."""
    swap=[]
    for a,b in zip(frame.canonical_a,frame.canonical_b):
        lo,hi=sorted((a,b))
        bit=hashlib.sha256(json.dumps([int(seed),lo,hi],separators=(',',':')).encode()).digest()[0]&1
        swap.append(bool(bit ^ int(a>b)))
    swap=np.asarray(swap,dtype=bool); data=frame.copy()
    for x,y in [('a','b'),('drug_A','drug_B'),('canonical_a','canonical_b')]:
        data.loc[swap,[x,y]]=frame.loc[swap,[y,x]].to_numpy()
    return data,np.where(swap,'BA','AB')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Input CSV with smilesa,smilesb')
    parser.add_argument('--weights',type=Path,default=None,help='Trained 2-class weights; default <model-dir>/best.h5')
    parser.add_argument('--model-dir',type=Path,default=Path('trained_model'),help='Optional directory with best.h5 and config.json')
    parser.add_argument('--tokenizer',type=Path,default=Path('token_id.json'))
    parser.add_argument('--core-dir',type=Path,default=Path('.'),help='Directory with MeTDDI model source modules')
    parser.add_argument('--out',type=Path,default=Path('predictions.csv'))
    parser.add_argument('--direction',choices=('single','mean'),default='single',help='single: stable single orientation; mean: average AB/BA')
    parser.add_argument('--direction-seed',type=int,default=42)
    parser.add_argument('--seed',type=int,default=None,help='Network initializer seed; used only for model construction')
    parser.add_argument('--dropout',type=float,default=None,help='Training FC dropout (default from config or 0.7)')
    parser.add_argument('--encoder-dropout',action='store_true',default=None)
    parser.add_argument('--threshold',type=float,default=0.5)
    parser.add_argument('--batch-size',type=int,default=1)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    if args.batch_size<1: parser.error('--batch-size must be >=1')
    if not 0<=args.threshold<=1: parser.error('--threshold must be in [0,1]')
    config_file=args.model_dir/'config.json'
    config=json.loads(config_file.read_text()) if config_file.is_file() else {}
    if config and config.get('format') not in (None,'metddi_smiles_binary_v1'):
        raise ValueError(f'Unsupported config format in {config_file}')
    seed=args.seed if args.seed is not None else int(config.get('seed',42))
    dropout=args.dropout if args.dropout is not None else float(config.get('dropout',.7))
    encoder_dropout=args.encoder_dropout if args.encoder_dropout is not None else bool(config.get('encoder_dropout',False))
    if not 0<=dropout<1: parser.error('--dropout must be in [0,1)')
    weights=args.weights if args.weights is not None else args.model_dir/'best.h5'
    if not weights.is_file(): raise FileNotFoundError(f'Missing final trained weights: {weights}')
    if not args.tokenizer.is_file(): raise FileNotFoundError(f'Missing tokenizer: {args.tokenizer}')
    expected_hash=config.get('tokenizer_sha256')
    if expected_hash and hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()!=expected_hash:
        raise RuntimeError('Tokenizer differs from the one used in training')
    raw=pd.read_csv(args.input)
    if not {'smilesa','smilesb'}.issubset(raw.columns): raise ValueError('CSV requires smilesa and smilesb columns')
    if raw.empty: raise ValueError('Input CSV is empty')
    frame=load_csv(args.input,labeled=False)
    _, Mol_Tokenizer = core.initialize_modules(args.core_dir)
    tokenizer=Mol_Tokenizer(str(args.tokenizer))
    model=build_model(tokenizer,pretrained=None,seed=seed,dropout=dropout,encoder_dropout=encoder_dropout)
    # Strictly restore the complete trained binary checkpoint; no original 4-class weights needed.
    model.load_weights(str(weights))
    if args.direction=='mean':
        mol_map=build_map([frame],tokenizer)
        p_ab=predict(model,frame,tokenizer,mol_map,args.batch_size)
        p_ba=predict(model,swap_ab(frame),tokenizer,mol_map,args.batch_size)
        probabilities=(p_ab+p_ba)/2
        raw['p_ab']=p_ab; raw['p_ba']=p_ba; raw['abba_abs_gap']=np.abs(p_ab-p_ba)
    else:
        oriented,directions=select_direction(frame,args.direction_seed)
        mol_map=build_map([oriented],tokenizer)
        probabilities=predict(model,oriented,tokenizer,mol_map,args.batch_size)
        raw['inference_direction']=directions
    raw['probability_positive']=probabilities
    raw['predicted_label']=(probabilities>=args.threshold).astype(int)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    raw.to_csv(args.out,index=False)
    log.info('Saved %d predictions | weights=%s | direction=%s | %s',len(raw),weights,args.direction,args.out)


if __name__=='__main__': main()
