function y=check47(x,L,ok)
a=x(:,1); m=a>0 & logical(ok); w=x(:,13:21); z=x(:,4:12);
g=@(t) mean(10*log10((sum(w.*exp(2*z.*t),2)+double(sum(w,2)==0))./(sum(w,2)+double(sum(w,2)==0))));
target=g(a.*m); v=L*(a-sum(a.*m)/max(1,sum(m))).*m;
lo=-1;hi=2;
for j=1:36
 c=(lo+hi)/2;
 if g(m.*min(1,max(0,c+v)))<target
 lo=c;
 else
 hi=c;
 end
end
u=m.*min(1,max(0,hi+v))*(target>0);
y=[u,double(u>0)];
end
