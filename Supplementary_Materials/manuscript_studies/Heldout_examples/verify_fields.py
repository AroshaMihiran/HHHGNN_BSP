"""Verify the scaffold figure arrays and scores against the FEM inputs and frozen-test exports.

Run check_original_forces.py and check_saved_reconstructions.py first to prepare
independent checks of the per-node exported forces and the two inverse return solves.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd


def verify(dataset, release, fields, checks, output):
    metrics = pd.read_csv(fields/'example_metrics.csv').set_index(['case', 'model'])
    targets = pd.read_csv(release/'split_accuracy.csv').query("model=='M1' and split=='test'")
    extent = (targets.FEM_max - targets.FEM_min).set_axis(pd.MultiIndex.from_frame(targets[['task', 'target']]))
    expected = pd.read_csv(checks/'case_test_context.csv').set_index(['case', 'model', 'task', 'target']).value
    forces = pd.read_csv(checks/'original_load_audit.csv').set_index(['case', 'model'])
    returns = pd.read_csv(checks/'archived_reconstructed_nrmse.csv').set_index(['case', 'model'])
    verification = []
    for case in metrics.index.get_level_values('case').unique():
        with np.load(fields/f'fields_{case}.npz') as data:
            case_dir = dataset/case
            joints = pd.read_csv(case_dir/'Joint_coordinate_FEM.csv').set_index('Joint_ID').loc[data['joint_ids']]
            obs = pd.read_csv(case_dir/'Joint_results_FEM.csv').query("Load_Case=='COMBO_SW_IL_WL'").set_index('Joint_ID').loc[joints.index]
            beams = pd.read_csv(case_dir/'Member.csv').set_index('Member_ID').loc[data['member_ids']]
            links = pd.read_csv(case_dir/'Link.csv').set_index('Link_ID').loc[data['link_ids']]

            truth = obs[['Disp_U1_m', 'Disp_U3_m', 'Rot_R2_rad']].to_numpy()
            np.testing.assert_allclose(truth, data['fem_motion'], rtol=1e-12, atol=1e-12)
            component_mask = joints.Connection_Type.ne('transom-ledger-offset')
            xmask = component_mask & ~joints.Connection_Type.isin(['ledger-joint', 'transom-ledger'])
            motion_masks = np.column_stack((xmask,component_mask,component_mask))
            np.testing.assert_array_equal(motion_masks, data['forward_mask'])
            free = (joints.Z.abs().ge(1e-6) & joints.Connection_Type.ne('bracing-base-offset')
                    & ~(joints.has_putlog.eq(1) & joints.restrain_U3.eq(1))).to_numpy()
            np.testing.assert_array_equal(free, data['free_z'])
            gravity = -joints.self_weight_kN.to_numpy()
            live = -(joints.working_load_kN + joints.impact_load_kN).to_numpy()
            assert not live[~free].any()
            np.testing.assert_allclose(live, data['true_live_z_kN'], atol=1e-12)
            np.testing.assert_allclose(gravity, data['gravity_z_kN'], atol=1e-12)
            net = gravity + live + obs.React_F3_kN.to_numpy()
            np.testing.assert_allclose(net, data['fem_force'][:,1], rtol=1e-12, atol=1e-12)
            diameter = beams.Diameter_mm.to_numpy()
            bore = diameter - 2 * beams.Thickness_mm.to_numpy()
            ei = beams.Elastic_Modulus_MPa.to_numpy() * np.pi*(diameter**4-bore**4)/64*1e-9
            ku = links.KUz_kN_per_m.to_numpy()
            np.testing.assert_allclose(ei, data['fem_beam'][:,1], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(ku, data['fem_link'][:,1], rtol=1e-12, atol=1e-12)
            emask = ~beams.Member_Type.str.contains('transom', case=False).to_numpy()
            kmask = ku > 0
            np.testing.assert_array_equal(emask, data['beam_mask'][:,1])
            np.testing.assert_array_equal(kmask, data['link_mask'][:,1])
            assert data['force_mask'][:,1].all()
            for model, display in [('A1','GNN'),('A7','HHH+Phy')]:
                row = metrics.loc[(case, model)]
                native_force = forces.loc[(case, display)]
                assigned = free & (live!=0)
                unassigned = free & ~assigned
                peak = np.argmax(abs(live))
                assert row.peak_ref_joint == joints.index[peak] == native_force.largest_applied_joint
                assert row.live_sites == assigned.sum() == native_force.loaded
                assert row.free_z == free.sum() == native_force.free
                recovered = data[f'inverse_live_z_kN_{model}']
                np.testing.assert_allclose(recovered[free], data[f'inverse_force_{model}'][free,1]-gravity[free], rtol=1e-12, atol=1e-12)
                assert np.isnan(recovered[~free]).all()
                np.testing.assert_allclose([recovered[peak],live[peak]], [row.peak_pred_signed_kN,row.peak_ref_signed_kN])
                for name,mask in [('free',free),('unloaded',unassigned),('loaded',assigned)]:
                    np.testing.assert_allclose(rmse(recovered-live,mask),row[f'{name}_live_rmse_kN'],atol=1e-12)
                assert abs(np.max(abs(recovered[unassigned]))-row.max_unloaded_abs_kN)<1e-12
                values = {}
                for task, key in [('forward','forward_direct'),('return','inverse_motion')]:
                    motion = data[f'{key}_{model}']
                    for i, channel in enumerate(('Ux','Uz','Ry')):
                        values[task,channel] = 1e5*rmse(motion[:,i]-truth[:,i],motion_masks[:,i])/extent['forward',channel]
                        np.testing.assert_allclose(values[task,channel], row[f'{task}_{channel}_nrmse'],atol=1e-10)
                for channel,key,reference,mask in [('EI','beam',ei,emask),('KUz','link',ku,kmask),
                                                   ('Sz','force',net,np.ones(len(net),dtype=bool))]:
                    delta = data[f'inverse_{key}_{model}'][:,1]-reference
                    values['inverse',channel] = 100*rmse(delta,mask)/extent['inverse',channel]
                    np.testing.assert_allclose(values['inverse',channel], row[f'inverse_{channel}_nrmse'],atol=1e-10)
                for task in ('forward','inverse'):
                    values[task,'EQ'] = row[f'{task}_eq']
                def archive(task,ch):
                    if task == 'return':
                        return returns.loc[(case,display),ch]
                    return expected.loc[(case,'M'+model[1:],task,ch)]
                for (task,channel),new in values.items():
                    prior = archive(task,channel)
                    verification.append((case,model,task,channel,new,prior,abs(prior-new)))
                verification.append((case,model,'inverse','peak_live_kN',-recovered[peak],
                                     native_force.inferred_there_kN,abs(recovered[peak]+native_force.inferred_there_kN)))
    report = pd.DataFrame(verification,columns=['case','model','task','quantity','figure','archive','absolute_difference'])
    report.to_csv(output,index=False)
    print(report.groupby(['task','quantity']).absolute_difference.max().to_string())


def rmse(delta,mask):
    return np.sqrt(np.mean(np.square(np.asarray(delta,dtype=float)[mask])))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('dataset','release','fields','checks','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    verify(args.dataset,args.release,args.fields,args.checks,args.output)
