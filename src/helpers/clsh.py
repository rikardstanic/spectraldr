from sklearn.neighbors import KNeighborsClassifier
import numpy as np

def train_test_indices(y, n_splits, split_kind, ptrain):
    splits=[]
    if split_kind=="random":
        for i in range(n_splits):
            mask=np.random.choice(2, len(y), replace=True, p=(ptrain, 1-ptrain))==0
            train_ind, test_ind=mask.nonzero()[0], (~mask).nonzero()[0]
            splits.append((train_ind, test_ind))
    elif split_kind=="uniform":
        unique=np.unique(y)
        for i in range(n_splits):
            train_ind, test_ind=np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32)
            for l in unique:
                ind=(y==l).nonzero()[0]
                np.random.shuffle(ind)
                m=int(np.ceil(ptrain*len(ind)))
                train_ind=np.concatenate((train_ind, ind[:m]))
                test_ind=np.concatenate((test_ind, ind[m:]))
            splits.append((train_ind, test_ind))
    else:
        raise Exception(f"Unsupported split kind '{split_kind}'!")
    return splits
            


def averaged_classification(X, y, inst=None, n_splits=100, split_kind="random", \
                            ptrain=0.7, **knc_kwargs):
    metrics={"train_avg": 0.0, \
             "test_avg": 0.0, \
             "train_min": float("inf"), \
             "test_min": float("inf"), \
             "train_max": -float("inf"), \
             "test_max": -float("inf")}
    
    if inst is None:
        inst=KNeighborsClassifier(**knc_kwargs)

    splits=train_test_indices(y, n_splits, split_kind, ptrain)
        
    for split in splits:
        train_ind, test_ind=split

        X_train, y_train=X[train_ind, :], y[train_ind]
        X_test, y_test=X[test_ind, :], y[test_ind]

        inst.fit(X_train, y_train)
        y_pred=inst.predict(X_train)
        score=len((y_pred==y_train).nonzero()[0])/len(y_train)
        metrics["train_avg"]+=score
        if score<metrics["train_min"]:
            metrics["train_min"]=score
        if score>metrics["train_max"]:
            metrics["train_max"]=score
        y_pred=inst.predict(X_test)
        score=len((y_pred==y_test).nonzero()[0])/len(y_test)
        metrics["test_avg"]+=score
        if score<metrics["test_min"]:
            metrics["test_min"]=score
        if score>metrics["test_max"]:
            metrics["test_max"]=score
        
    metrics["train_avg"]/=n_splits
    metrics["test_avg"]/=n_splits
    
    return metrics

