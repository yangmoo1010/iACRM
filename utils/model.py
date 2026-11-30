#!/usr/bin/env python3
"""Shared MeTDDI binary model and SMILES featurization.

Used by both train.py and run_inference.py. The original atom/motif
encoder source modules are dependencies, not duplicated here.
"""
import os
for k,v in {'TF_CPP_MIN_LOG_LEVEL':'2','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}.items(): os.environ.setdefault(k,v)
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem

FEATURE_KEYS=['molecule_sequence1','molecule_sequence2','adj_matrix1','adj_matrix2','dist_matrix1','dist_matrix2','atom_features1','atom_features2','adjoin_matrix1_atom','adjoin_matrix2_atom','dist_matrix1_atom','dist_matrix2_atom','atom_match_matrix1','atom_match_matrix2','sum_atoms1','sum_atoms2']

def canon(value):
    if pd.isna(value) or not str(value).strip(): raise ValueError('Empty SMILES')
    mol = Chem.MolFromSmiles(str(value).strip())
    if mol is None or mol.GetNumAtoms()==0: raise ValueError(f'Invalid SMILES: {value}')
    return Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)


def load_csv(path, labeled=True):
    """Preserve original row order; canonicalize both SMILES and reject duplicate/conflicting training pairs."""
    df = pd.read_csv(path)
    required = {'smilesa','smilesb'} | ({'label'} if labeled else set())
    if not required.issubset(df.columns): raise ValueError(f'{path}: missing columns {sorted(required-set(df.columns))}')
    if len(df)==0: raise ValueError(f'Empty CSV: {path}')
    data = df.copy()
    for col in ('smilesa','smilesb'):
        data[col] = [canon(v) for v in data[col]]
    if labeled:
        raw = pd.to_numeric(data.label,errors='raise')
        if raw.isna().any() or not raw.isin([0,1]).all(): raise ValueError('label must be numeric 0 or 1 (Negative=0, Positive=1)')
        data['label'] = raw.astype(int)
        if data.label.nunique()!=2: raise ValueError('Training requires at least one example of each label')
        keys = [tuple(sorted((a,b))) for a,b in zip(data.smilesa,data.smilesb)]
        if len(set(keys))!=len(keys): raise ValueError('Duplicate unordered molecular pairs in training input; deduplicate and resolve labels first')
    data['pair_id'] = np.arange(len(data),dtype=int)
    data['a'], data['b'] = data.smilesa, data.smilesb
    data['drug_A'], data['drug_B'] = data.smilesa, data.smilesb
    data['canonical_a'], data['canonical_b'] = data.smilesa, data.smilesb
    if not labeled: data['label'] = 0  # placeholder; never interpreted as a true inference label
    return data


def swap_ab(frame):
    result=frame.copy()
    for a,b in [('a','b'),('drug_A','drug_B'),('canonical_a','canonical_b')]:
        result[a],result[b] = frame[b].to_numpy(),frame[a].to_numpy()
    return result


def augment_abba(frame):
    return pd.concat([frame,swap_ab(frame)],ignore_index=True).drop_duplicates(['pair_id','canonical_a','canonical_b']).reset_index(drop=True)


def initialize_modules(core_dir):
    global tf, Graph_Bert_Dataset_fine_tune, get_adj_matrix, get_dist_matrix, molgraph_rep, Mol_Tokenizer
    folder=str(Path(core_dir).resolve())
    if folder not in sys.path: sys.path.insert(0,folder)
    import tensorflow as tf
    from dataset_processed import Graph_Bert_Dataset_fine_tune,get_adj_matrix,get_dist_matrix,molgraph_rep
    from utils import Mol_Tokenizer
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if hasattr(tf.config.experimental,'enable_op_determinism'): tf.config.experimental.enable_op_determinism()
    return tf, Mol_Tokenizer


def build_map(frames,tokenizer,cache_path=None):
    path=Path(cache_path) if cache_path else None
    cache=np.load(path,allow_pickle=True).item() if path and path.is_file() else {}
    molecules=set().union(*(set(d.drug_A)|set(d.drug_B) for d in frames))
    for smi in sorted(molecules-set(cache)):
        ids,edges,cliques=tokenizer.tokenize(smi)
        cache[smi]=dict(nums_list=ids,edges=edges,cliques=cliques,adj_matrix=get_adj_matrix(ids,edges),dist_matrix=get_dist_matrix(ids,edges),single_dict=molgraph_rep(smi,cliques))
    if path:
        path.parent.mkdir(parents=True,exist_ok=True)
        np.save(path,cache)
    return cache


def dataset(frame,tokenizer,mol_map,batch_size,row_ids=False):
    df=frame.copy().reset_index(drop=True)
    df['DDI'] = np.arange(len(df),dtype=int) if row_ids else df.label.astype(int)
    raw=Graph_Bert_Dataset_fine_tune(df,df.copy(),df.copy(),tokenizer=tokenizer,map_dict=mol_map,batch_size=batch_size,label_field='DDI').get_data()[0]
    ds=raw.map(lambda *x:(dict(zip(FEATURE_KEYS,x[:16])),tf.cast(tf.squeeze(x[16],axis=-1),tf.int32)),num_parallel_calls=1)
    options=tf.data.Options(); options.experimental_deterministic=True
    options.threading.private_threadpool_size=2; options.threading.max_intra_op_parallelism=2
    return ds.with_options(options).prefetch(1)


def build_model(tokenizer,pretrained,seed=42,dropout=.7,encoder_dropout=False):
    """Exact original MeTDDI 4-class graph, loading strict pretrained weights before replacing only last head."""
    from tensorflow.keras import Input,Model
    from tensorflow.keras.layers import Dense,Dropout,Concatenate
    from model_atom_level import EncoderModel_atom
    from model_motif_level import EncoderModel_motif,Co_Attention_Layer
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(int(seed))
    d,dff=512,512
    mi=Input((None,),name='molecule_sequence'); mj=Input((None,None),name='adj_matrix'); mk=Input((None,None),name='dist_matrix')
    ai=Input((None,61),name='atom_features'); aj=Input((None,None),name='atom_adj_matrix'); ak=Input((None,None),name='atom_dist_matrix')
    am=Input((None,None),name='atom_match_matrix'); an=Input((None,None),name='sum_atoms')
    atom,*_,mask_atom=EncoderModel_atom(num_layers=2,d_model=256,dff=dff,num_heads=8)(ai,adjoin_matrix=aj,dist_matrix=ak,atom_match_matrix=am,sum_atoms=an,training=None if encoder_dropout else False)
    motif,*_,mask_motif=EncoderModel_motif(num_layers=4,d_model=d,dff=dff,num_heads=8,input_vocab_size=tokenizer.get_vocab_size)(mi,adjoin_matrix=mj,dist_matrix=mk,atom_level_features=atom,training=None if encoder_dropout else False)
    encoder=Model([ai,aj,ak,am,an,mi,mj,mk],[motif,mask_motif,atom])
    m1,m2=Input((None,),name='molecule_sequence1'),Input((None,),name='molecule_sequence2')
    ma1,ma2=Input((None,None),name='adj_matrix1'),Input((None,None),name='adj_matrix2')
    md1,md2=Input((None,None),name='dist_matrix1'),Input((None,None),name='dist_matrix2')
    a1,a2=Input((None,61),name='atom_features1'),Input((None,61),name='atom_features2')
    aa1,aa2=Input((None,None),name='adjoin_matrix1_atom'),Input((None,None),name='adjoin_matrix2_atom')
    ad1,ad2=Input((None,None),name='dist_matrix1_atom'),Input((None,None),name='dist_matrix2_atom')
    am1,am2=Input((None,None),name='atom_match_matrix1'),Input((None,None),name='atom_match_matrix2')
    sa1,sa2=Input((None,None),name='sum_atoms1'),Input((None,None),name='sum_atoms2')
    inputs=[a1,aa1,ad1,am1,sa1,m1,ma1,md1,a2,aa2,ad2,am2,sa2,m2,ma2,md2]
    x1,_,_=encoder([a1,aa1,ad1,am1,sa1,m1,ma1,md1]); x2,_,_=encoder([a2,aa2,ad2,am2,sa2,m2,ma2,md2])
    co=Co_Attention_Layer(d,k=128,name='Co_attention_layer')
    fc1,drop1=Dense(d//2,activation='relu'),Dropout(dropout)
    fc2,drop2=Dense(d//4,activation='relu'),Dropout(dropout)
    original_head=Dense(4,activation='softmax'); wa,wb=Dense(d),Dense(d)
    x1,x2,*_=co([wa(x1),wb(x2)]); x=drop1(fc1(Concatenate()([x1,x2]))); x=drop2(fc2(x))
    original=Model(inputs,original_head(x))
    if pretrained is not None: original.load_weights(str(pretrained))
    encoder.trainable=True
    binary=Dense(2,activation='softmax',name='binary_head',kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed),bias_initializer='zeros')
    model=Model(inputs,binary(x))
    expected={id(w) for layer in (encoder,wa,wb,co,fc1,fc2,binary) for w in layer.trainable_weights}
    if {id(w) for w in model.trainable_weights}!=expected: raise RuntimeError('Unexpected model weights/topology')
    return model



