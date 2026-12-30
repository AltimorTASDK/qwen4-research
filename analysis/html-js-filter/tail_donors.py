"""Compare earlier blocks in this same draft on the direct path to later queries."""
import torch
from tail_sensitivity import T, TRACE, CACHE, rows, PAIR, mix_float, later_query, save
from tail_lens import GROUP, MID, R, W

DONORS={27641:'match(flat)',27656:'search(flat)',29777:'url_dangerous(flat)',
        65782:'has_script_scheme(tail) A',69732:'has_script_scheme(tail) B',
        193908:'audit(alt)',198269:'audit(cleaned)'}
def main():
    edits,labels=[],[]
    for l in [16,18,24]:
        cue='prefix' if l==24 else 'again'
        basis=R[l].T@W[GROUP[cue]].float().T
        d=basis.mean(1)
        subspace=torch.linalg.qr(basis,mode='reduced').Q
        d=d/d.norm()
        def change(t):
            assert TRACE.ids[t-1:t+1]==[413,696]
            return rows(f'model.layers.{l}.output',[t])[0]-rows(f'model.layers.{l-1}.output',[t])[0]
        target=change(T)
        for t,name in [(T,'self'),*DONORS.items()]:
            delta=change(t)-target
            component=(delta@d)[:,None]*d
            group=(delta@subspace)@subspace.T
            for label,z in [('block',delta),('component',component),('rest',delta-component),
                            ('subspace',group),('orthogonal',delta-group)]:
                edits.append(z)
                labels.append(dict(layer=l,donor=t,name=name,edit=label,norm=float(z.norm())))
    edits=torch.stack(edits)
    final=rows('model.layers.39.output',[T])[0]
    def gap(z):
        return mix_float(final+z,'hyper_connection_mixer')[0]@PAIR
    ref=gap(0)
    total=edits.clone()
    for l in (27,31,35,39):
        add,sc,url,other=later_query(l,edits)
        total+=add
        for i,record in enumerate(labels):
            record[f'L{l}_matchSC']=float(sc[i])
            record[f'L{l}_url']=float(url[i])
            record[f'L{l}_searchSC']=float(other[i])
    for i,val in enumerate(gap(total)-ref):
        labels[i]['delta']=float(val)
    save('tail-donors.csv',labels)
if __name__=='__main__':
    main()
