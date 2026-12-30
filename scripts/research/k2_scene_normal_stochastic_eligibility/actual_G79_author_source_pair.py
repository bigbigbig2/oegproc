from actual_normal_stationarity import *
def main():
 rows={r["slot"]:r for r in json.loads((OUT/"actual_top10_source_stationarity_receipt.json").read_text())["source_rows"]}
 a=np.load(S/"mat_079.npy",mmap_mode="r");b=np.load(S/"mat_186.npy",mmap_mode="r")
 assert a.shape==b.shape==(2048,2048,9)
 ss=tt=nn=0;maxd=cross=norma=normb=0.
 for y in range(0,2048,256):
  x=a[y:y+256,:,3:5];v=b[y:y+256,:,3:5];d=x-v;nn+=d.size;ss+=int(np.count_nonzero(d));tt+=float(np.sum(d*d,dtype=np.float64));maxd=max(maxd,float(np.max(np.abs(d))));cross+=float(np.sum(x*v,dtype=np.float64));norma+=float(np.sum(x*x,dtype=np.float64));normb+=float(np.sum(v*v,dtype=np.float64))
 dump(OUT/"actual_G79_author_source_pair.json",dict(slots=[229,517],source_SHA=[rows[229]["actual_source_native_SHA"],rows[517]["actual_source_native_SHA"]],actual_normal_field_B=[rows[229]["actual_paid_normal_B"],rows[517]["actual_paid_normal_B"]],exact_element_fraction=1-ss/nn,rms=float(np.sqrt(tt/nn)),max_abs=maxd,cosine=float(cross/np.sqrt(norma*normb)),diff_energy_relative=tt/norma,scope="Native canonical signed GL XY source pair, not a new candidate. Very strong deterministic same-coordinate source overlap; actual data difference and all bindings remain to be paid. Not a stochastic phase swap or quality claim."))
if __name__=="__main__":main()
