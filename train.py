#!/usr/bin/env python3
"""MeTDDI/iACRM binary fine-tuning from CSV columns smilesa,smilesb,label.

Two modes: fixed G1 final refit (29/9/9) or validation-based early stopping.
Both modes use head -> full -> full,
learning rates 1e-3/1e-4/1e-5, FC dropout .7, pretrained 4-class network.
The original MeTDDI source modules, token_id.json and weights_unseenDDIs.h5
are required but are not bundled into this script.
"""
import os
for k, v in {'TF_CPP_MIN_LOG_LEVEL':'2','CUBLAS_WORKSPACE_CONFIG':':4096:8','TF_DETERMINISTIC_OPS':'1','TF_CUDNN_DETERMINISTIC':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}.items(): os.environ.setdefault(k,v)
import argparse
import hashlib
import json
import logging
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem

log = logging.getLogger('MeTDDI')
FEATURE_KEYS = ['molecule_sequence1','molecule_sequence2','adj_matrix1','adj_matrix2','dist_matrix1','dist_matrix2','atom_features1','atom_features2','adjoin_matrix1_atom','adjoin_matrix2_atom','dist_matrix1_atom','dist_matrix2_atom','atom_match_matrix1','atom_match_matrix2','sum_atoms1','sum_atoms2']


from model import load_csv, swap_ab, augment_abba, build_map, dataset, build_model
import model as core

def predict_probabilities(model,frame,tokenizer,mol_map,batch_size):
    """Preserve sample order even when original TensorFlow dataset reorders batches."""
    ds=dataset(frame,tokenizer,mol_map,batch_size,row_ids=True)
    ids,probs=[],[]
    for inputs,indices in ds:
        output=np.asarray(model(inputs,training=False))
        if output.ndim!=2 or output.shape[1]!=2: raise RuntimeError(f'Unexpected output dimensions: {output.shape}')
        ids.extend(np.asarray(indices).reshape(-1).tolist()); probs.extend(output[:,1].tolist())
    ids=np.asarray(ids,dtype=int); probs=np.asarray(probs,dtype=float)
    if not np.array_equal(np.sort(ids),np.arange(len(frame))) or not np.isfinite(probs).all(): raise RuntimeError('Missing/duplicated/nonfinite predictions')
    result=np.empty(len(frame),dtype=float); result[ids]=probs
    return result


def predict_symmetric(model,frame,tokenizer,mol_map,batch_size):
    """Evaluate both input orders; aggregate probabilities per original unordered pair."""
    ab=predict_probabilities(model,frame,tokenizer,mol_map,batch_size)
    ba=predict_probabilities(model,swap_ab(frame),tokenizer,mol_map,batch_size)
    return (ab+ba)/2,ab,ba


def compute_metrics(y,p):
    from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, f1_score, accuracy_score, balanced_accuracy_score, log_loss
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    predicted=(p>=.5).astype(int)
    metrics=dict(n=int(len(y)),positive=int((y==1).sum()),negative=int((y==0).sum()),
                 auroc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else np.nan,
                 aupr=float(average_precision_score(y,p)) if len(np.unique(y))==2 else np.nan,
                 mcc=float(matthews_corrcoef(y,p)),f1=float(f1_score(y,p,zero_division=0)),
                 accuracy=float(accuracy_score(y,predicted)),
                 balanced_accuracy=float(balanced_accuracy_score(y,predicted)) if len(np.unique(y))==2 else np.nan,
                 ce=float(log_loss(y,np.column_stack([1-p,p]),labels=[0,1])))
    return metrics


def evaluate_and_save(model,frame,split,tokenizer,mol_map,args,out):
    probabilities,ab,ba=predict_symmetric(model,frame,tokenizer,mol_map,args.eval_batch_size)
    result=frame[['pair_id','smilesa','smilesb','label']].copy().reset_index(drop=True)
    result['probability_positive']=probabilities
    result['predicted_label']=(probabilities>=.5).astype(int)
    result['p_ab']=ab; result['p_ba']=ba; result['abba_abs_gap']=np.abs(ab-ba)
    result.to_csv(out/f'{split}_predictions.csv',index=False)
    metrics=compute_metrics(result.label,probabilities)
    metrics.update(split=split,mode=args.mode,mean_abba_gap=float(np.mean(np.abs(ab-ba))))
    log.info('EVAL | %s | n=%d | AUROC=%.5f | AUPR=%.5f | MCC=%.5f | F1=%.5f | ACC=%.5f | BACC=%.5f | CE=%.5f',
             split,metrics['n'],metrics['auroc'],metrics['aupr'],metrics['mcc'],metrics['f1'],metrics['accuracy'],metrics['balanced_accuracy'],metrics['ce'])
    return metrics


def train(args):
    from sklearn.model_selection import train_test_split
    if args.batch_size<1 or args.seed<0 or any(x<=0 for x in args.epochs+args.lrs): raise ValueError('Invalid epochs, LRs, batch size, or seed')
    if not 0<=args.dropout<1 or args.weight_decay<0 or args.clipnorm<0: raise ValueError('Invalid dropout or optimizer settings')
    if not 0<=args.test_fraction<1 or args.eval_batch_size<1: raise ValueError('Invalid test fraction/evaluation batch size')
    if args.mode=='earlystop' and (not 0<args.val_fraction<1 or args.patience<1 or args.min_delta<0): raise ValueError('Invalid early stopping settings')
    data=load_csv(args.input,True)
    out=Path(args.out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output directory is not empty: {out}')
    if not Path(args.tokenizer).is_file(): raise FileNotFoundError(f'Tokenizer missing: {args.tokenizer}')
    if not args.from_scratch and not Path(args.pretrained).is_file(): raise FileNotFoundError(f'Original pretrained weights missing: {args.pretrained}')

    # Split original unordered pairs BEFORE augmenting. External test CSV is never used for selection.
    test_data=load_csv(args.test_input,True) if args.test_input is not None else None
    if test_data is not None:
        keys_train={tuple(sorted((a,b))) for a,b in zip(data.smilesa,data.smilesb)}
        keys_test={tuple(sorted((a,b))) for a,b in zip(test_data.smilesa,test_data.smilesb)}
        if keys_train & keys_test: raise ValueError(f'Test CSV overlaps with training CSV in {len(keys_train & keys_test)} unordered SMILES pairs')
    if args.test_fraction>0:
        if test_data is not None: raise ValueError('Use either --test-input or --test-fraction, not both')
        work_data,test_data=train_test_split(data,test_size=args.test_fraction,stratify=data.label,random_state=args.seed)
        work_data=work_data.copy().reset_index(drop=True); test_data=test_data.copy().reset_index(drop=True)
        if test_data.label.nunique()!=2: raise ValueError('Holdout test must contain both labels')
    else: work_data=data.copy()
    if args.mode=='earlystop':
        train_data,val_data=train_test_split(work_data,test_size=args.val_fraction,stratify=work_data.label,random_state=args.seed)
        train_data=train_data.copy().reset_index(drop=True); val_data=val_data.copy().reset_index(drop=True)
        if train_data.label.nunique()!=2 or val_data.label.nunique()!=2: raise ValueError('Each train/validation split must contain both classes')
        training_epochs=list(args.max_epochs)
    else:
        train_data=work_data.copy().reset_index(drop=True); val_data=None; training_epochs=list(args.epochs)

    out.mkdir(parents=True,exist_ok=True)
    global tf
    tf, Mol_Tokenizer = core.initialize_modules(args.core_dir)
    random.seed(args.seed); np.random.seed(args.seed); tf.keras.utils.set_random_seed(args.seed)
    tokenizer=Mol_Tokenizer(str(args.tokenizer))
    augmented=(augment_abba(train_data) if args.augment else train_data.copy()).sample(frac=1,random_state=args.seed).reset_index(drop=True)
    validation=(augment_abba(val_data) if args.augment else val_data.copy()) if val_data is not None else None
    log.info('Mode=%s | augment=%s | total=%d | train=%d | train_rows=%d | validation=%d | train_positive=%d | train_negative=%d',
             args.mode,args.augment,len(data),len(train_data),len(augmented),0 if val_data is None else len(val_data),int(train_data.label.sum()),int((train_data.label==0).sum()))
    mol_map=build_map([x for x in (augmented,validation,test_data) if x is not None],tokenizer,out/'molecule_cache.npy' if args.cache else None)
    model=build_model(tokenizer,Path(args.pretrained) if not args.from_scratch else None,args.seed,args.dropout,args.encoder_dropout)
    ds=dataset(augmented,tokenizer,mol_map,args.batch_size)
    va_ds=dataset(validation,tokenizer,mol_map,args.batch_size) if validation is not None else None
    flags=[(layer,layer.trainable) for layer in model.layers]
    full_ids={id(w) for w in model.trainable_weights}
    head=model.get_layer('binary_head')
    records=[]; selected_epochs=[]
    for stage,(lr,epochs) in enumerate(zip(args.lrs,training_epochs),1):
        for layer,flag in flags: layer.trainable=(layer is head) if stage==1 else flag
        expected={id(w) for w in head.trainable_weights} if stage==1 else full_ids
        if {id(w) for w in model.trainable_weights}!=expected: raise RuntimeError(f'Trainable variables mismatch at stage {stage}')
        kw={'learning_rate':float(lr)}
        if args.clipnorm>0: kw['global_clipnorm']=args.clipnorm
        if args.weight_decay>0 and stage>1: kw['weight_decay']=args.weight_decay
        optimizer=tf.keras.optimizers.Adam(**kw)
        model.compile(optimizer=optimizer,loss=tf.keras.losses.SparseCategoricalCrossentropy(),metrics=['sparse_categorical_accuracy'])
        log.info('Stage %d/3 | mode=%s | lr=%g | max_epochs=%d | trainable=%d',stage,'head' if stage==1 else 'full',lr,epochs,sum(int(np.prod(w.shape)) for w in model.trainable_weights))
        class EpochLogger(tf.keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                v=logs or {}
                log.info('Stage %d epoch %d/%d | loss=%.6f | val_loss=%.6f | train_acc=%.4f | val_acc=%.4f',stage,epoch+1,epochs,v.get('loss',np.nan),v.get('val_loss',np.nan),v.get('sparse_categorical_accuracy',np.nan),v.get('val_sparse_categorical_accuracy',np.nan))
        callbacks=[EpochLogger()]
        checkpoint_path=out/f'stage{stage}.h5'
        if args.mode=='earlystop':
            # ModelCheckpoint keeps the best validation checkpoint even in Keras versions
            # where EarlyStopping only restores weights when patience is exhausted.
            callbacks.extend([
                tf.keras.callbacks.ModelCheckpoint(str(checkpoint_path),monitor='val_loss',mode='min',save_best_only=True,save_weights_only=True,verbose=0),
                tf.keras.callbacks.EarlyStopping(monitor='val_loss',mode='min',patience=args.patience,min_delta=args.min_delta,restore_best_weights=True)
            ])
        history=model.fit(ds,validation_data=va_ds,epochs=epochs,verbose=args.verbose,callbacks=callbacks)
        losses=np.asarray(history.history.get('loss',[]),dtype=float)
        if not len(losses) or not np.isfinite(losses).all(): raise RuntimeError(f'Invalid training loss at stage {stage}')
        if args.mode=='earlystop':
            val_losses=np.asarray(history.history.get('val_loss',[]),dtype=float)
            if len(val_losses)!=len(losses) or not np.isfinite(val_losses).all(): raise RuntimeError(f'Invalid validation loss at stage {stage}')
            chosen=int(val_losses.argmin())+1
            # Stage next always continues from the best observed validation checkpoint.
            model.load_weights(str(checkpoint_path))
        else:
            if len(losses)!=epochs: raise RuntimeError(f'Incomplete fixed training at stage {stage}')
            chosen=epochs
        selected_epochs.append(chosen)
        for j in range(len(losses)):
            records.append({'stage':stage,'epoch':j+1,'lr':lr,'selected':j+1==chosen,**{k:float(v[j]) for k,v in history.history.items()}})
        for layer,flag in flags: layer.trainable=flag
        if args.mode=='fixed': model.save_weights(str(checkpoint_path))
        pd.DataFrame(records).to_csv(out/'train_history.csv',index=False)
        log.info('Stage %d selected epoch=%d (ran %d epochs)',stage,chosen,len(losses))

    model.save_weights(str(out/'best.h5'))
    config={'format':'metddi_smiles_binary_v1','mode':args.mode,'source_csv':str(Path(args.input).resolve()),'seed':args.seed,'dropout':args.dropout,'encoder_dropout':args.encoder_dropout,'batch_size':args.batch_size,'lrs':list(args.lrs),'epochs':training_epochs,'selected_epochs':selected_epochs,'clipnorm':args.clipnorm,'weight_decay':args.weight_decay,'pretrained':None if args.from_scratch else str(Path(args.pretrained).resolve()),'pretrained_sha256':hashlib.sha256(Path(args.pretrained).read_bytes()).hexdigest() if not args.from_scratch else None,'tokenizer_sha256':hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest(),'train_examples':len(train_data),'validation_examples':0 if val_data is None else len(val_data),'test_examples':0 if test_data is None else len(test_data),'test_input':str(args.test_input) if args.test_input else None,'test_fraction':args.test_fraction,'evaluation_direction':'mean AB/BA probabilities; separate from deployment default single-direction','val_fraction':args.val_fraction if val_data is not None else 0,'patience':args.patience if val_data is not None else None,'min_delta':args.min_delta if val_data is not None else None,'augment':args.augment,'augmentation':'AB/BA after any train/validation split' if args.augment else 'disabled (original SMILES order only)','training':'fixed full-data G1 refit' if args.mode=='fixed' else 'validation-based three-stage early stopping, best val_loss per stage','prediction_default':'single direction deterministic SHA256 seed 42, optional AB/BA probability mean','threshold':0.5}
    (out/'config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False))
    split_parts=[train_data.assign(split='train')]
    if val_data is not None: split_parts.append(val_data.assign(split='validation'))
    if test_data is not None: split_parts.append(test_data.assign(split='test'))
    pd.concat(split_parts,ignore_index=True).to_csv(out/'splits.csv',index=False)
    (out/'best_epochs.json').write_text(json.dumps(dict(zip(('stage1','stage2','stage3'),selected_epochs)),indent=2))
    # Fixed mode reports resubstitution metrics on training data; these are not generalization estimates.
    # Earlystop mode adds validation metrics, while an optional held-out test is never used to choose epochs.
    evaluation=[]
    for split,frame in [('train',train_data),('validation',val_data),('test',test_data)]:
        if frame is not None and len(frame): evaluation.append(evaluate_and_save(model,frame,split,tokenizer,mol_map,args,out))
    pd.DataFrame(evaluation).to_csv(out/'metrics.csv',index=False)
    log.info('Saved final model to %s; metrics to %s',out/'best.h5',out/'metrics.csv')
    if test_data is None: log.warning('No independent test set supplied. train metrics are in-sample; validation was used for early stopping if enabled.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path,help='Training CSV containing smilesa,smilesb,label (0/1)')
    p.add_argument('--out',type=Path,default=Path('trained_model'))
    p.add_argument('--core-dir',type=Path,default=Path('.'),help='Directory with original MeTDDI modules')
    p.add_argument('--tokenizer',type=Path,default=Path('token_id.json'))
    p.add_argument('--pretrained',type=Path,default=Path('weights_unseenDDIs.h5'))
    p.add_argument('--from-scratch',action='store_true',help='Do not load MeTDDI 4-class pretrained weights')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--mode',choices=('fixed','earlystop'),default='fixed',help='fixed: full-data 29/9/9; earlystop: validation-based checkpoint selection')
    p.add_argument('--augment',action=argparse.BooleanOptionalAction,default=True,help='Enable AB/BA train/validation augmentation; --no-augment disables (default: enabled)')
    p.add_argument('--test-input',type=Path,default=None,help='Optional independent CSV smilesa,smilesb,label; evaluated once after training')
    p.add_argument('--test-fraction',type=float,default=0.,help='Optional held-out test fraction of input data, split before training (0 disables)')
    p.add_argument('--eval-batch-size',type=int,default=1,help='Evaluation batch size; default 1 avoids padding-related changes')
    p.add_argument('--epochs',nargs=3,type=int,default=[29,9,9],metavar=('STAGE1','STAGE2','STAGE3'),help='Epochs for fixed mode')
    p.add_argument('--max-epochs',nargs=3,type=int,default=[50,50,50],metavar=('STAGE1','STAGE2','STAGE3'),help='Upper bounds for earlystop mode')
    p.add_argument('--val-fraction',type=float,default=.15,help='Validation fraction for earlystop')
    p.add_argument('--patience',type=int,default=10,help='EarlyStopping patience')
    p.add_argument('--min-delta',type=float,default=1e-4,help='EarlyStopping minimum improvement')
    p.add_argument('--lrs',nargs=3,type=float,default=[1e-3,1e-4,1e-5],metavar=('STAGE1','STAGE2','STAGE3'))
    p.add_argument('--dropout',type=float,default=.7)
    p.add_argument('--encoder-dropout',action='store_true')
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--clipnorm',type=float,default=1.)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--cache',action='store_true',help='Save molecular feature cache (can be large)')
    p.add_argument('--verbose',type=int,default=0)
    args=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    train(args)


if __name__=='__main__': main()
