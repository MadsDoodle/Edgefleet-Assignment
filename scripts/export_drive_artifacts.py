"""Run in Colab. Read-only collection from completed runs; never deletes Drive data.
The resulting ZIP is for private review before publishing permitted materials.
"""
import argparse
from pathlib import Path
import hashlib, json, shutil, zipfile, tempfile
import pandas as pd


DEFAULT_BASE = Path('/content/drive/MyDrive/EdgeFleet-Cricket-Final/reference_baseline')


def export(base=DEFAULT_BASE, all_annotations=True, include_ablation_weights=False):
    BASE = Path(base)
    P1=BASE/'phase1/export'
    P2=BASE/'phase2/outputs_40'
    P3=BASE/'phase3/independent'
    P4=BASE/'phase4/four_class_video_baseline/caff0ddbc5df9950'
    P4B=BASE/'phase4b/6a53a72b80a11b2d'
    P4C=BASE/'phase4c/eb6eb2bf6e770a13'
    P6=BASE/'final_integration/outputs/phase4b/heldout_demo'
    P6B=BASE/'phase6b'
    R6B=P6B/'render_cached_v1'
    REF=BASE/'phase4/reference_source/dd447f70ba68f49b2247576ea266b0a8116a7acb'
    # Add all 52 structured annotation sets if desired. Only 4 fixed example videos are exported.
    DEST=BASE/'submission_exports'
    assert BASE.exists(), 'Mount Drive first.'
    DEST.mkdir(exist_ok=True)

    def sha(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(2**20),b''):h.update(b)
        return h.hexdigest()

    with tempfile.TemporaryDirectory(prefix='edgefleet_export_') as temp:
        root=Path(temp)/'edgefleet-cricket'
        root.mkdir()
        copied=[]; missing=[]
        def copy(src,rel,required=False):
            src=Path(src); target=root/rel
            if not src.is_file():
                missing.append({'source':str(src),'destination':str(rel),'required':required})
                print('MISSING',src)
                return False
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,target)
            copied.append({'destination':str(rel),'source':str(src),'bytes':target.stat().st_size,'sha256':sha(target)})
            return True
        def batch(src,names,rel):
            for name in names:copy(src/name,Path(rel)/name)
        def metric_dir(src,rel):
            if not src.is_dir():
                missing.append({'source':str(src),'destination':rel,'required':False});return
            for f in sorted(src.rglob('*')):
                if f.is_file() and f.suffix.lower() in {'.json','.csv','.md','.png','.yaml','.txt'}:
                    copy(f,Path(rel)/f.relative_to(src))
        copy(P1/'weights/detector_round1.pt','weights/detector_round1.pt',True)
        copy(P4B/'weights/activity_classifier.pt','weights/activity_classifier.pt',True)
        copy(P4/'outputs/weights/activity_classifier.pt','weights/activity_baseline_phase4.pt')
        copy(P4/'feature_config.json','configs/feature_config.json',True)
        copy(REF/'source_manifest.json','configs/source_manifest.json',True)
        for source, rel in [(P1/'detector_roles_v1.json','outputs/metrics/detector/detector_roles_v1.json'),
                            (P2/'phase2_aggregate_metrics.json','outputs/metrics/tracking/phase2_aggregate_metrics.json'),
                            (P4B/'phase4b_summary.json','outputs/metrics/activity/generalization/phase4b_summary.json'),
                            (P4C/'metrics/ablation_table.csv','outputs/metrics/activity/ablation/metrics/ablation_table.csv'),
                            (P6B/'cached_evaluation.csv','outputs/metrics/extended/cached_evaluation.csv')]:
            if not source.is_file():
                missing.append({'source':str(source),'destination':rel,'required':True})
        if (P1/'weights/detector_round1.pt').is_file() and (P4/'feature_config.json').is_file():
            cfg=json.loads((P4/'feature_config.json').read_text())
            assert sha(P1/'weights/detector_round1.pt')==cfg['detector_sha256'],'Wrong detector checkpoint!'
        batch(P1,['detector_roles_v1.json','environment.json','source_versions.json','raw_image_counts.csv','class_mapping.csv','merged_counts.csv','args.yaml','data.yaml','results.csv','results.png'],'outputs/metrics/detector')
        for name in ['confusion_matrix.png','confusion_matrix_normalized.png','BoxPR_curve.png','BoxP_curve.png','BoxR_curve.png','BoxF1_curve.png']:
            copy(P1/'evaluation'/name,'outputs/metrics/detector/'+name)
        batch(P2,['run_config.json','phase2_aggregate_metrics.json','phase2_quantitative_metrics.csv','phase2_summary.csv','role_stability_comparison.csv','role_stability_comparison.png','clip_diagnostic_distributions.png','video_selection_manifest.csv','failed_videos.csv'],'outputs/metrics/tracking')
        batch(P3,['source_status.csv','selected_clips.csv','duplicates.csv','rejected_sources.csv','failed_cuts.csv','dataset_summary.json','phase4_baseline_summary.json','split_distribution.csv','class_coverage.csv','dataset_diagnostics.png'],'outputs/metrics/dataset')
        copy(P3/'selected_clips.csv','data/selected_clips.csv')
        for name in ['manifest.csv','splits.csv','manifest_preview.csv','splits_preview.csv','legbye_reserved.csv','provenance.csv']:
            copy(P3/'data'/name,'data/'+name,required=name in {'manifest.csv','splits.csv'})
        # Confirm canonical training records are the same ones used by Phase 4.
        if (P4/'feature_config.json').is_file():
            cfg=json.loads((P4/'feature_config.json').read_text())
            for name,key in [('manifest.csv','manifest_sha256'),('splits.csv','splits_sha256')]:
                if (P3/'data'/name).exists():assert sha(P3/'data'/name)==cfg[key],f'{name} changed since training'
        batch(P4,['phase4_summary.json','environment.json','feature_coverage.csv'],'outputs/metrics/activity/baseline')
        metric_dir(P4/'outputs/metrics','outputs/metrics/activity/baseline/metrics')
        batch(P4B,['phase4b_summary.json','experiment.json','selected_strategy.json','development_manifest.csv'],'outputs/metrics/activity/generalization')
        metric_dir(P4B/'metrics','outputs/metrics/activity/generalization/metrics')
        metric_dir(P4C/'metrics','outputs/metrics/activity/ablation/metrics')
        copy(P4C/'phase4c_summary.json','outputs/metrics/activity/ablation/phase4c_summary.json')
        if include_ablation_weights:
            for model in ['scene_only','scene_pose']:
                copy(P4C/'weights'/model/'activity_classifier.pt',f'weights/ablation/{model}.pt')
        batch(P6,['clip_predictions.csv','failed_videos.csv','run_summary.json'],'outputs/metrics/integration')
        batch(P6B,['balanced_selection.csv','locked_protocol.json','development_view_comparison.csv','development_oof_view_predictions.csv','cached_test_predictions.csv','cached_evaluation.csv','selective_metrics.json','all_188_classification_report.csv','balanced_52_classification_report.csv','all_188_confusion.png','balanced_52_confusion.png','blind_review.csv'],'outputs/metrics/extended')
        batch(R6B,['clip_predictions.csv','failed_videos.csv','extended_report.json'],'outputs/metrics/extended/render_cached_v1')
        required_paths=[P6B/'balanced_selection.csv',R6B/'extended_report.json']
        if all(p.is_file() for p in required_paths):
            report=json.loads((R6B/'extended_report.json').read_text())
            assert report['diagnostics']['completed']==52 and report['diagnostics']['complete']
            selection=pd.read_csv(P6B/'balanced_selection.csv',dtype={'clip_id':str})
            assert len(selection)==52 and selection.clip_id.is_unique
            examples=selection.groupby('label',sort=False).head(1)
            for r in examples.itertuples():
                src=R6B/r.clip_id
                # Fixed first entry per class, not selected using prediction correctness.
                for file in ['annotated.mp4','detections.csv','frames.csv','annotations.json','summary.json']:
                    copy(src/file,f'outputs/demo/{r.label}/{file}',True)
            examples[['clip_id','label','source']].to_csv(root/'outputs/demo/example_index.csv',index=False)
            if all_annotations:
                for r in selection.itertuples():
                    for file in ['detections.csv','frames.csv','annotations.json','summary.json']:
                        copy(R6B/r.clip_id/file,f'outputs/metrics/extended/per_clip/{r.clip_id}/{file}')
        else:
            for path in required_paths:
                if not path.is_file():missing.append({'source':str(path),'destination':'outputs/demo','required':True})
        (root/'outputs/metrics/export_inventory.json').parent.mkdir(parents=True,exist_ok=True)
        (root/'outputs/metrics/export_inventory.json').write_text(json.dumps({'copied':copied,'missing':missing},indent=2))
        zip_path=DEST/'edgefleet_cricket_artifacts.zip'
        tmp_zip=Path(temp)/'edgefleet_cricket_artifacts.zip'
        with zipfile.ZipFile(tmp_zip,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for f in root.rglob('*'):
                if f.is_file():z.write(f,Path(root.name)/f.relative_to(root))
        shutil.copy2(tmp_zip,zip_path.with_suffix('.zip.partial'))
        zip_path.with_suffix('.zip.partial').replace(zip_path)
        print('ZIP:',zip_path,'MB:',round(zip_path.stat().st_size/1e6,1))
        print('Missing required:',[x for x in missing if x['required']])
        print('Review outputs/metrics/export_inventory.json, footage permissions and dataset terms before publishing.')
        assert not any(x['required'] for x in missing),'One or more mandatory artifacts are missing; ZIP is partial.'

    return zip_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=DEFAULT_BASE)
    p.add_argument('--no-per-clip', action='store_true', help='Omit the 52 optional annotation sets')
    p.add_argument('--include-ablation-weights', action='store_true')
    args = p.parse_args()
    export(args.base, not args.no_per_clip, args.include_ablation_weights)


if __name__ == '__main__':
    main()
