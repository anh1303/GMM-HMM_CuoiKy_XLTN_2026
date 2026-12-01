% Independent completion of S02 pp8-9; MATLAB/Octave unavailable: NOT_RUN.
% Use a TRAIN substitute filename explicitly, never official test.
function [VUSi, energy, MA, ZCr, T] = vus_completed(filename)
[s, fs] = audioread(filename); s=mean(s,2); s=s-mean(s);
D=length(s); L=round(.030*fs); U=round(.010*fs); win=hamming(L);
N=max(0,1+floor((D-L)/U)); energy=zeros(1,N); MA=energy; ZCr=energy; T=energy; VUS=energy;
for i=1:N
 frame=s((i-1)*U+(1:L)).*win;
 energy(i)=mean(frame.^2); MA(i)=mean(abs(frame));
 ZCr(i)=.5*sum(abs(diff(sign(frame)))); T(i)=L/2+(i-1)*U;
end
Ethres=mean(energy)/2; ZCRthres=1.5*mean(ZCr)-.3*std(ZCr);
for i=1:N
 if energy(i)>Ethres, VUS(i)=1;
 elseif ZCr(i)>ZCRthres, VUS(i)=.5;
 else, VUS(i)=0;
 end
end
% Categorical nearest; source asks linear for illustration, not valid labels.
if N>=2, VUSi=interp1(T,VUS,0:D-1,'nearest','extrap');
elseif N==1, VUSi=repmat(VUS,1,D);
else, VUSi=zeros(1,D); end
figure; plot((0:D-1)/fs,s); hold on; plot((0:D-1)/fs,VUSi);
end
