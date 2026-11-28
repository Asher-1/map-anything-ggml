import sys,json
d=json.loads(sys.stdin.read()); t=d['timing_ms']
st=t['stage1_p50']; 
keys=[k for k in t if k.startswith('glue_') or k.startswith('refiner_')]
print('p50 %.1f  s1 %.1f  s2 %.1f  s3 %.1f  | glue total %.1f'%(t['inference_p50'],st,t['stage2_point_head'],t['stage3_refiner'],t['inference_p50']-st-t['stage2_point_head']-t['stage3_refiner']))
print('  '+'  '.join('%s %.1f'%(k.replace('refiner_','r_'),t[k]) for k in keys if not isinstance(t[k],(dict,list))))
